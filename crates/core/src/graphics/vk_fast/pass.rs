//! Submitting a render pass: its images, what it has to wait for, and its way to the encoder.
//! That writes each draw once, and leaves vertices, indices and textures where the application
//! has them.
use super::draws::{Draws, InlineClear, Pass, Targets};
use super::*;
use g31_linux::{PassWaits, ReadBuffer};

/// The images of a pass as its caller describes them.
struct Images<'a> {
    size: [u32; 2],
    /// Some can be without a buffer. These take no color.
    slots: &'a [abi::ColorAttachment],
    depth: Option<Depth<'a>>,
    resolve: Option<&'a abi::ColorAttachment>,
    /// Zero or four.
    samples: u32,
}

#[derive(Clone, Copy)]
struct Depth<'a> {
    desc: &'a abi::DepthAttachment,
    buffer: &'a Buffer,
    format: DepthFormat,
}

/// The memory behind a handle.
///
/// # Safety
/// It is null, or the caller keeps the buffer for as long as the result lives.
unsafe fn buffer<'a>(handle: Handle) -> io::Result<&'a Buffer> {
    let buffer = handle.cast::<Buffer>();
    match buffer.is_aligned() {
        // SAFETY: just what the caller promises.
        true => unsafe { buffer.as_ref() }.ok_or_else(|| refused!()),
        false => Err(refused!()),
    }
}

fn depth_format(d: &abi::DepthAttachment) -> io::Result<DepthFormat> {
    if d.reserved == [0; 2]
        && d.offset.is_multiple_of(64)
        && d.load_op <= abi::LOAD_OP_DONT_CARE
        && d.stencil_load_op <= abi::LOAD_OP_DONT_CARE
        && (0.0..=1.0).contains(&d.clear_depth)
    {
        let alone = d.stencil_load_op == abi::LOAD_OP_DONT_CARE && d.clear_stencil == 0;
        match d.format {
            abi::DEPTH_D24S8 => return Ok(DepthFormat::D24S8),
            abi::DEPTH_D16 if alone => return Ok(DepthFormat::D16),
            abi::DEPTH_D32F if alone => return Ok(DepthFormat::D32F),
            _ => (),
        }
    }
    Err(refused!())
}

/// Whether four samples of these images can be drawn with such masks.
fn valid_msaa4(
    size: [u32; 2],
    colors: &[abi::ColorAttachment],
    depth: Option<&abi::DepthAttachment>,
    coverage: &[abi::Coverage4],
) -> bool {
    let fits = |c: &abi::ColorAttachment| {
        // A slot can be empty.
        c.bo.is_null()
            || c.width >= size[0] && c.height >= size[1] && c.load_op <= abi::LOAD_OP_DONT_CARE
    };
    colors.iter().all(fits)
        && depth.is_none_or(|d| depth_format(d).is_ok())
        && coverage
            .iter()
            .all(|s| s.mask <= 15 && s.alpha_to_coverage <= 1)
}

/// The caller orders the clears by the draws behind them, those with nothing to draw included.
fn check_depth_clears(
    clears: &[abi::DepthClear],
    size: [u32; 2],
    draws: u32,
    alone: bool,
) -> io::Result<()> {
    if !clears.is_empty()
        && (!alone
            || clears.len() > abi::MAX_DEPTH_CLEARS
            || size.into_iter().any(|n| !(1..=16384).contains(&n))
            || !clears.is_sorted_by_key(|c| c.before_draw)
            || clears.iter().any(|c| {
                c.before_draw > draws
                    || !(0.0..=1.0).contains(&c.depth)
                    || !g31_abi::rect_fits(c.rect, size)
            }))
    {
        return Err(refused!());
    }
    Ok(())
}

/// Put the clears of the depth between the others.
fn with_depth_clears(others: &mut Vec<InlineClear>, clears: &[abi::DepthClear]) {
    others.extend(clears.iter().map(|c| {
        let clear = RectClear {
            depth: Some(c.depth),
            scissor: Some(c.rect.map(|n| n as i32)),
            ..Default::default()
        };
        (c.before_draw, None, clear)
    }));
    others.sort_by_key(|c| c.0);
}

/// The clears between the draws, for several images or samples, and `before` in front.
fn clears_of(
    found: &draws::Draws<'_>,
    before: Option<RectClear>,
    clears: &[InlineClear],
) -> Vec<PassClear> {
    let clear = |behind: usize, slot: Option<u8>, clear: RectClear| {
        let mut masks = [0; 8];
        if let Some(mask) = slot.and_then(|slot| masks.get_mut(usize::from(slot))) {
            *mask = clear.color_mask;
        }
        PassClear {
            behind,
            clear,
            masks,
        }
    };
    let seen = |c: &&InlineClear| c.2.scissor.is_none_or(|r| r[2] > 0 && r[3] > 0);
    let clears = clears.iter().filter(seen);
    let between = clears.map(|&(at, slot, c)| clear(found.in_front(at), slot, c));
    let before = before.map(|c| clear(0, None, c));
    before.into_iter().chain(between).collect()
}

impl<'a> Images<'a> {
    fn of(pass: &Pass<'a>) -> io::Result<Self> {
        let desc = pass.desc;
        if desc.color_count as usize > abi::MAX_COLOR_ATTACHMENTS || !desc.depth.is_aligned() {
            return Err(refused!());
        }
        // SAFETY: the caller lends the attachments for this call.
        let (slots, depth) = unsafe {
            (
                draws::lent(desc.colors, desc.color_count)?,
                desc.depth.as_ref(),
            )
        };
        let size = [desc.width, desc.height];
        let found = |desc: &'a abi::DepthAttachment| {
            io::Result::Ok(Depth {
                desc,
                // SAFETY: the same.
                buffer: unsafe { buffer(desc.bo)? },
                format: depth_format(desc)?,
            })
        };
        let images = Self {
            size,
            slots,
            depth: depth.map(found).transpose()?,
            resolve: pass.resolve,
            samples: if pass.coverage.is_some() { 4 } else { 0 },
        };
        // The depth has no stencil beside it.
        let alone = images.depth.filter(|z| z.format != DepthFormat::D24S8);
        check_depth_clears(pass.clears, size, pass.steps.len() as u32, alone.is_some())?;
        let has_stencil = |state: &abi::DrawDesc| state.stencil_test != 0;
        let other = alone.is_some() && pass.states.iter().any(has_stencil);
        let fits = |masks: &[abi::Coverage4]| {
            masks.len() == pass.states.len() && valid_msaa4(size, slots, depth, masks)
        };
        if other || !pass.coverage.is_none_or(fits) {
            return Err(refused!());
        }
        Ok(images)
    }

    /// The handles of the buffers of all images that the pass or its draws use, in order.
    fn handles(&self, lists: &[abi::Lists]) -> io::Result<Vec<u32>> {
        let depth = self.depth.iter().map(|z| z.desc.bo);
        let colors = self.slots.iter().chain(self.resolve).map(|c| c.bo);
        let mut all: Vec<Handle> = colors.chain(depth).collect();
        for list in lists {
            // SAFETY: the caller lends them for the time of the call.
            let textures = unsafe { draws::lent(list.textures, list.texture_count)? };
            all.extend(textures.iter().map(|t| t.bo));
        }
        // SAFETY: the same.
        let handle = |&bo: &Handle| unsafe { buffer(bo) }.map(Buffer::handle).ok();
        let mut handles: Vec<u32> = all.iter().filter_map(handle).collect();
        handles.sort_unstable();
        handles.dedup();
        Ok(handles)
    }
}

impl<'a> Depth<'a> {
    fn attached(&self) -> io::Result<DepthStencil<'a>> {
        Ok(DepthStencil {
            format: self.format,
            buffer: self.buffer,
            offset: u32::try_from(self.desc.offset).map_err(|_| refused!())?,
            stride: self.desc.stride,
            clear_depth: self.desc.clear_depth,
            clear_stencil: self.desc.clear_stencil,
        })
    }

    fn has(&self, op: u32) -> bool {
        self.desc.load_op == op || self.desc.stencil_load_op == op
    }

    /// Whether the pass keeps the depth or the stencil that are there.
    fn is_kept(&self) -> bool {
        self.has(abi::LOAD_OP_LOAD)
    }

    fn reservation(&self) -> u64 {
        self.buffer.mapping().reservation
    }

    /// The depth and the stencil that a clear leaves everywhere.
    fn value(&self) -> (u32, u8) {
        (self.desc.clear_depth.to_bits(), self.desc.clear_stencil)
    }

    /// Whether `SessionState::depth_uniform` can tell its value.
    fn is_known(&self, samples: u32) -> bool {
        samples == 0 && self.format == DepthFormat::D24S8 && self.desc.offset == 0
    }

    /// A clear of one of both if the pass keeps the other one. Reading them back restores both.
    fn half_clear(&self) -> Option<RectClear> {
        let d = self.desc;
        let clears = |op: u32| op == abi::LOAD_OP_CLEAR;
        (self.is_kept() && self.has(abi::LOAD_OP_CLEAR)).then(|| RectClear {
            depth: clears(d.load_op).then_some(d.clear_depth),
            stencil: clears(d.stencil_load_op).then_some((d.clear_stencil, 255)),
            ..RectClear::default()
        })
    }
}

impl SessionState {
    /// Submit copies and lists of mipmaps that wait for others if the pass uses their images.
    fn flush_for(
        &mut self,
        session: &VkSession,
        images: &Images<'_>,
        lists: &[abi::Lists],
    ) -> io::Result<()> {
        if self.pending_copies.is_empty() && self.pending_mips.is_empty() {
            return Ok(());
        }
        let handles = images.handles(lists)?;
        self.flush_pending_copies_if_touched(&session.pooled, &handles)?;
        self.flush_pending_mips_if_touched(&session.pooled, &handles)
    }

    /// The last jobs with these buffers, each of them once.
    pub fn last_of(&self, reservations: impl IntoIterator<Item = u64>) -> Vec<&Fence> {
        let mut all: Vec<&Fence> = Vec::new();
        let found = reservations.into_iter();
        for fence in found.filter_map(|res| self.last_fence.get(&res)) {
            if !all.iter().any(|known| known.id() == fence.id()) {
                all.push(fence);
            }
        }
        all
    }

    /// Whether a pass whose draws have no use for the depth can go without it. What it leaves
    /// there is there already, or nobody has asked for anything.
    fn spares(&self, z: &Depth<'_>, samples: u32) -> bool {
        !z.has(abi::LOAD_OP_CLEAR)
            || !z.is_kept()
                && z.is_known(samples)
                && self.depth_uniform.get(&z.reservation()) == Some(&z.value())
    }
}

/// What a pass does with its images.
struct Plan<'a> {
    images: Images<'a>,
    colors: Vec<Option<MrtColor<'a>>>,
    /// None if no draw has a use for it.
    depth: Option<Depth<'a>>,
    /// Where the mean of the samples goes. Nobody asks for these, nor for the depth.
    resolve: Option<(ColorAttachment<'a>, u64)>,
}

impl<'a> Plan<'a> {
    /// `clears` are the colors to start with if the description does not have them.
    fn new(
        images: Images<'a>,
        depth: Option<Depth<'a>>,
        clears: Option<&[ClearColor; abi::MAX_COLOR_ATTACHMENTS]>,
    ) -> io::Result<Self> {
        let size = images.size;
        let mut colors = Vec::with_capacity(images.slots.len());
        for (i, c) in images.slots.iter().enumerate() {
            if c.bo.is_null() {
                colors.push(None);
                continue;
            }
            let format = targets::format(c.format).ok_or_else(|| refused!())?;
            let target = attached(c, size)?;
            target.buffer.set_target_format(format);
            colors.push(Some(MrtColor {
                target,
                opaque: false,
                format,
                offset: c.offset,
                load: match c.load_op {
                    abi::LOAD_OP_CLEAR => ColorLoad::Clear(match clears {
                        Some(colors) => colors[i],
                        None => c.clear_rgba.into(),
                    }),
                    abi::LOAD_OP_DONT_CARE => ColorLoad::Clear(ClearColor::default()),
                    _ => ColorLoad::Keep,
                },
            }));
        }
        let resolve = match images.resolve {
            Some(to) => {
                let fits = to.offset.is_multiple_of(64) && to.load_op == abi::LOAD_OP_DONT_CARE;
                let one = images.slots.iter().all(|c| c.format == to.format);
                if !fits || !one || [to.width, to.height] != size || images.samples == 0 {
                    return Err(refused!());
                }
                Some((attached(to, size)?, to.offset))
            }
            None => None,
        };
        Ok(Self {
            images,
            colors,
            depth,
            resolve,
        })
    }

    /// The images with samples and depths of the pass.
    fn own(&self) -> impl Iterator<Item = &'a Buffer> {
        let colors = self.colors.iter().flatten().map(|c| c.target.buffer);
        colors.chain(self.depth.map(|z| z.buffer))
    }

    /// The memory that the pass writes.
    fn written(&self) -> impl Iterator<Item = &'a Buffer> {
        let resolved = self.resolve.map(|(to, _)| to.buffer);
        self.own()
            .filter(move |_| resolved.is_none())
            .chain(resolved)
    }

    /// What it reads at most, besides what its draws do.
    fn read(&self) -> impl Iterator<Item = &'a Buffer> {
        self.own().filter(|_| self.resolve.is_some())
    }

    /// Leave out the loads that the first draw makes useless.
    fn leave_out_loads(&mut self, found: &Draws<'_>) {
        let keeps = |c: &MrtColor<'_>| c.load.is_keep();
        if self.colors.iter().flatten().any(keeps)
            && found.uses.clears.is_empty()
            && let Some(first) = found.iter().next()
            && keep::replaces(&first, self.images.size, self.colors.len())
        {
            for color in self.colors.iter_mut().flatten() {
                color.load = ColorLoad::Clear(ClearColor::default());
            }
        }
    }

    /// The tiles that the pass can stay in, because nothing changes in the others.
    fn tiles(&self, st: &SessionState, found: &Draws<'_>) -> Option<[u32; 4]> {
        let keeps = |c: &MrtColor<'_>| c.load.is_keep();
        let keeps = self.colors.iter().flatten().all(keeps)
            && self
                .depth
                .is_none_or(|z| z.is_kept() && z.half_clear().is_none())
            && self.own().next().is_some();
        if !keeps || self.resolve.is_some() {
            return None;
        }
        let size = self.images.size;
        let quiet = |buffer: &Buffer| st.is_quiet(buffer);
        let draws = found.iter().map(|draw| keep::reach(size, &draw, quiet));
        let clears = found.uses.clears.iter().map(|(.., clear)| clear.scissor);
        keep::tiles(size, draws.chain(clears))
    }

    /// Hand the pass to the encoder. None if it cannot resolve the samples.
    fn run(
        &self,
        session: &VkSession,
        st: &SessionState,
        found: &mut Draws<'_>,
        waits: &[&Fence],
    ) -> io::Result<Option<Fence>> {
        let depth = self.depth;
        let tile_bounds = self.tiles(st, found);
        let clears = std::mem::take(&mut found.uses.clears);
        let buffers = std::mem::take(&mut found.uses.buffers);
        let buffers = buffers
            .iter()
            .map(|(buffer, [vertex, fragment])| ReadBuffer {
                buffer,
                vertex: *vertex,
                fragment: *fragment,
            });
        let buffers: Vec<_> = buffers.collect();
        let queries = found.counters();
        let waits = PassWaits {
            fragment: waits,
            writes: &st.active_writes,
            queries: &queries,
            buffers: &buffers,
            ..PassWaits::default()
        };
        let targets = DrawTargets {
            size: self.images.size,
            colors: &self.colors,
            depth: match depth {
                Some(z) => Some(z.attached()?),
                None => None,
            },
            restore: depth.is_some_and(|z| z.is_kept()),
            only_depth: depth.is_some_and(|z| z.desc.stencil_load_op != abi::LOAD_OP_LOAD),
            samples: self.images.samples,
            resolve: self.resolve,
            opts: ListSubmitOpts {
                tile_bounds,
                ..ListSubmitOpts::default()
            },
            ..DrawTargets::default()
        };
        let first = depth.and_then(|z| z.half_clear());
        let device = &session.pooled_fpk;
        loop {
            let clears = clears_of(found, first, &clears);
            let fence = device.try_submit_ops(&targets, &found.sequence(), &clears, waits)?;
            if fence.is_some() || self.resolve.is_some() {
                return Ok(fence);
            }
            // The others are better off without those that it has no form for.
            match found.retain(|call| device.accepts(call)) {
                0 => return Err(unsupported!()),
                others => report(format_args!("{others} draws of a pass were left out")),
            }
        }
    }
}

/// An image that a pass draws to or resolves its samples to.
fn attached<'a>(c: &abi::ColorAttachment, size: [u32; 2]) -> io::Result<ColorAttachment<'a>> {
    Ok(ColorAttachment {
        // SAFETY: the caller of the pass keeps the memory of its images for this call.
        buffer: unsafe { buffer(c.bo)? },
        size,
        stride: c.stride,
        bgra: targets::blue_first(c.format),
    })
}

/// Submit a pass. False if it could not resolve its samples, which its caller has to do then.
/// `again` marks the second attempt after memory ran out.
pub(super) fn submit(session: &VkSession, pass: &Pass<'_>, again: bool) -> io::Result<bool> {
    let images = Images::of(pass)?;
    let mut guard = session.state.lock().unwrap_or_else(|e| e.into_inner());
    let st = &mut *guard;
    st.settling.next_pass();
    st.settle_asked(session)?;
    st.flush_for(session, &images, pass.lists)?;
    st.throttle()?;

    let targets = Targets {
        size: images.size,
        colors: images.slots,
        depth: images.depth.map(|z| z.desc),
    };
    let mut found = draws::collect(session, st, pass, targets, again)?;
    with_depth_clears(&mut found.uses.clears, pass.clears);
    let uses = &found.uses;
    // A pass without any image only counts samples.
    let no_color = images.slots.iter().all(|c| c.bo.is_null());
    let used = no_color || uses.tests_depth || uses.writes_depth;
    let depth = images
        .depth
        .filter(|z| used || !st.spares(z, images.samples));
    let changes_depth = uses.writes_depth;
    let mut plan = Plan::new(images, depth, pass.colors.as_ref())?;
    plan.leave_out_loads(&found);

    let reservation = |buffer: &Buffer| buffer.mapping().reservation;
    let written: Few<u64, 10> = Few::of(plan.written().map(reservation));
    let mut read = std::mem::take(&mut found.uses.read);
    let sampled = std::mem::take(&mut found.uses.sampled);
    for other in sampled
        .iter()
        .map(|&(res, _)| res)
        .chain(plan.read().map(reservation))
    {
        if !read.contains(&other) {
            read.push(other);
        }
    }
    for &reservation in &read {
        st.wait_pending_transfer(reservation)?;
    }
    // Each image that the pass writes belongs to the session from here on. So do those that it
    // reads, if nobody else has them, as the GPU can write them later without a wait.
    let before = st.active_writes.len();
    for buffer in plan.written() {
        if let Err(e) = st.ensure_write(buffer, true) {
            st.rollback_new_writes(before);
            return Err(e);
        }
    }
    for &(_, handle) in &sampled {
        // SAFETY: the caller keeps the images of its draws, which `collect` has looked at.
        st.try_hold_rt(unsafe { &*handle.cast::<Buffer>() });
    }
    plan.read().for_each(|buffer| st.try_hold_rt(buffer));

    let waits = st.last_of(read.iter().chain(&*written).copied());
    match plan.run(session, st, &mut found, &waits) {
        Ok(Some(fence)) => {
            st.record_rw_fence(fence, &read, &written);
            // Every part of the depth has the same value then.
            if let Some(z) = depth.filter(|z| z.is_known(plan.images.samples))
                && !no_color
                && !changes_depth
                && [z.desc.load_op, z.desc.stencil_load_op] == [abi::LOAD_OP_CLEAR; 2]
            {
                st.depth_uniform.insert(z.reservation(), z.value());
            }
            Ok(plan.resolve.is_some())
        }
        Ok(None) => {
            st.rollback_new_writes(before);
            drop(found);
            drop(guard);
            let whole = Pass {
                resolve: None,
                ..*pass
            };
            submit(session, &whole, again).map(|_| false)
        }
        Err(e) => {
            st.rollback_new_writes(before);
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clears_of_depths_come_between_the_others() {
        let first = abi::DepthClear {
            before_draw: 0,
            rect: [3, 5, 41, 33],
            depth: 0.25,
        };
        let last = abi::DepthClear {
            before_draw: 3,
            rect: [22, 9, 21, 35],
            depth: 0.625,
        };
        let patches = [
            first,
            abi::DepthClear {
                before_draw: 1,
                ..last
            },
            abi::DepthClear {
                before_draw: 1,
                ..first
            },
            last,
        ];
        check_depth_clears(&patches, [64; 2], 3, true).unwrap();
        // They come between the clears of colors, those of one place in order.
        let color = |at| {
            let clear = RectClear {
                color: [at; 4].into(),
                color_mask: 15,
                ..RectClear::default()
            };
            (u32::from(at), Some(2), clear)
        };
        let mut all = vec![color(0), color(2)];
        with_depth_clears(&mut all, &patches);
        let order: Vec<_> = all
            .iter()
            .map(|&(at, slot, c)| (at, slot, c.depth))
            .collect();
        assert_eq!(
            order,
            [
                (0, Some(2), None),
                (0, None, Some(0.25)),
                (1, None, Some(0.625)),
                (1, None, Some(0.25)),
                (2, Some(2), None),
                (3, None, Some(0.625)),
            ]
        );
        let depth = all[1].2;
        assert_eq!((depth.color_mask, depth.stencil), (0, None));
        assert_eq!(depth.scissor, Some([3, 5, 41, 33]));
        assert!(check_depth_clears(&[first], [64; 2], 0, true).is_ok());
        assert!(check_depth_clears(&[first], [64; 2], 0, false).is_err());
        assert!(check_depth_clears(&[last, first], [64; 2], 3, true).is_err());
        for bad in [
            last,
            abi::DepthClear {
                rect: [0, 0, 0, 1],
                ..first
            },
            abi::DepthClear {
                rect: [u32::MAX, 0, 1, 1],
                ..first
            },
            abi::DepthClear {
                rect: [0, 62, 1, 3],
                ..first
            },
            abi::DepthClear {
                depth: f32::NAN,
                ..first
            },
            abi::DepthClear {
                depth: 1.1,
                ..first
            },
        ] {
            assert!(check_depth_clears(&[first, bad], [64; 2], 2, true).is_err());
        }
    }

    #[test]
    fn a_depth_without_a_stencil_has_its_storage_and_no_stencil_operations() {
        let d = abi::DepthAttachment {
            bo: null_mut(),
            offset: 128,
            stride: 64,
            load_op: abi::LOAD_OP_LOAD,
            stencil_load_op: abi::LOAD_OP_DONT_CARE,
            clear_depth: 0.75,
            clear_stencil: 0,
            format: abi::DEPTH_D16,
            reserved: [0; 2],
        };
        assert_ne!(crate::TABLE.header.features & g31_abi::GRAPHICS_VK_D16, 0);
        for op in [
            abi::LOAD_OP_CLEAR,
            abi::LOAD_OP_DONT_CARE,
            abi::LOAD_OP_LOAD,
        ] {
            let z = abi::DepthAttachment { load_op: op, ..d };
            assert_eq!(depth_format(&z).unwrap(), DepthFormat::D16);
        }
        for (format, name) in [
            (abi::DEPTH_D24S8, DepthFormat::D24S8),
            (abi::DEPTH_D32F, DepthFormat::D32F),
        ] {
            let z = abi::DepthAttachment { format, ..d };
            assert_eq!(depth_format(&z).unwrap(), name);
        }
        for bad in [
            abi::DepthAttachment { format: 3, ..d },
            abi::DepthAttachment {
                reserved: [1, 0],
                ..d
            },
            abi::DepthAttachment {
                reserved: [0, 1],
                ..d
            },
            abi::DepthAttachment { offset: 127, ..d },
            abi::DepthAttachment { load_op: 3, ..d },
            abi::DepthAttachment {
                stencil_load_op: abi::LOAD_OP_LOAD,
                ..d
            },
            abi::DepthAttachment {
                stencil_load_op: abi::LOAD_OP_CLEAR,
                ..d
            },
            abi::DepthAttachment {
                clear_depth: f32::NAN,
                ..d
            },
            abi::DepthAttachment {
                clear_depth: -0.01,
                ..d
            },
            abi::DepthAttachment {
                clear_stencil: 1,
                ..d
            },
        ] {
            assert!(depth_format(&bad).is_err());
        }
    }

    #[test]
    fn passes_with_four_samples_need_room_and_valid_masks() {
        let color = abi::ColorAttachment {
            bo: std::ptr::dangling_mut::<u64>().cast(),
            offset: 64,
            width: 31,
            height: 9,
            stride: 128,
            format: VK_FMT_R8G8B8A8_UNORM,
            load_op: abi::LOAD_OP_CLEAR,
            clear_rgba: [0; 4],
            image_uid: 1,
        };
        let depth = abi::DepthAttachment {
            bo: null_mut(),
            offset: 128,
            stride: 128,
            load_op: abi::LOAD_OP_CLEAR,
            stencil_load_op: abi::LOAD_OP_LOAD,
            clear_depth: 1.,
            clear_stencil: 0,
            format: abi::DEPTH_D24S8,
            reserved: [0; 2],
        };
        let state = abi::Coverage4 {
            mask: 5,
            alpha_to_coverage: 1,
        };
        let valid =
            |colors: &[abi::ColorAttachment], z: abi::DepthAttachment, s: abi::Coverage4| {
                valid_msaa4([31, 9], colors, Some(&z), &[s])
            };
        assert!(valid(&[color], depth, state));
        let narrow = abi::ColorAttachment { width: 30, ..color };
        let large = abi::ColorAttachment { width: 64, ..color };
        let empty = abi::ColorAttachment {
            bo: null_mut(),
            ..narrow
        };
        let halves = abi::ColorAttachment {
            format: VK_FMT_R16G16_SFLOAT,
            ..color
        };
        assert!(valid(&[empty, halves, large], depth, state));
        assert!(!valid(&[color, narrow], depth, state));
        assert!(!valid(
            &[color],
            abi::DepthAttachment {
                clear_depth: f32::NAN,
                ..depth
            },
            state
        ));
        assert!(!valid(
            &[color],
            depth,
            abi::Coverage4 { mask: 16, ..state }
        ));
        assert!(!valid(
            &[color],
            depth,
            abi::Coverage4 {
                alpha_to_coverage: 2,
                ..state
            }
        ));
    }
}
