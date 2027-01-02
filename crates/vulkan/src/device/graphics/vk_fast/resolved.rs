//! A pass of a submission. It holds all objects that its draws name, and
//! describes the pass to the core.
use super::recorded::{Drawn, Entry, RecordedLists, RecordedPass, RecordedState, Split};
use super::*;

type Resolve<T> = std::result::Result<T, Error>;

/// The buffers that shaders read, one list after the other, and the memory behind them.
struct Buffers {
    all: InlineVec<abi::BoundUbo, 2>,
    memories: SmallList<Arc<memory::Allocation>, 2>,
}

// SAFETY: the addresses are those of buffer objects, which the memories keep.
unsafe impl Send for Buffers {}
unsafe impl Sync for Buffers {}

impl Buffers {
    fn with_capacity(count: usize) -> Self {
        Self {
            all: InlineVec::with_cap(count),
            memories: SmallList::with_capacity(count.min(1)),
        }
    }

    fn push(&mut self, set: u32, binding: u32, view: memory::View) {
        self.all.push(abi::BoundUbo {
            set,
            binding,
            bo: view.memory.bo,
            offset: view.offset,
            range: view.range,
        });
        // Programs have few allocations. To keep one twice does no harm.
        const FEW: usize = 4;
        let known = self.memories.iter().take(FEW);
        if !known.into_iter().any(|m| Arc::ptr_eq(m, &view.memory)) {
            self.memories.push(view.memory);
        }
    }

    /// Whether any of them is in this part of the memory.
    fn overlap(&self, memory: &memory::Allocation, range: &Range<u64>) -> bool {
        let mut all = self.all.as_slice().iter();
        all.any(|b| b.bo == memory.bo && overlap(&(b.offset..b.offset + b.range), range))
    }
}

/// What draws have besides numbers, push constants and descriptors.
struct ResolvedState {
    pipeline: Arc<VkPipeline>,
    vbs: SmallList<(BindingInfo, Arc<memory::Allocation>, u64, u64), 2>,
    index: Option<(Arc<memory::Allocation>, u64, u64, u32)>,
    counter: Option<Arc<Counter>>,
}

enum ResolvedEntry {
    Draws(Box<ResolvedState>),
    Clear(InlineClear),
}

/// Where the buffers and the textures of some draws are in the lists of the pass.
#[derive(Clone, Default)]
struct ResolvedLists {
    buffers: Range<usize>,
    textures: Range<usize>,
}

/// An image, what becomes of it at the start, and the color for that.
type ResolvedColor = (Arc<image::Binding>, u32, [u32; 4]);

/// The draws and clears of a pass with their final numbers.
struct Numbered<'a> {
    steps: Cow<'a, [abi::Step]>,
    clears: Cow<'a, [abi::DepthClear]>,
    splits: Cow<'a, [Split]>,
}

pub(crate) struct ResolvedPass {
    tile_resolve: Option<u64>,
    size: [u32; 2],
    samples: vk::SampleCountFlags,
    /// None for an empty slot.
    colors: SmallList<Option<ResolvedColor>, 1>,
    depth: Option<(Arc<image::Binding>, u32, u32, f32, u8)>,
    depth_clears: Vec<abi::DepthClear>,
    drawn: Arc<Drawn>,
    states: SmallList<ResolvedEntry, 2>,
    lists: SmallList<ResolvedLists, 2>,
    buffers: Buffers,
    textures: SmallList<Texture, 2>,
    indirect: Vec<(u32, Place<Arc<memory::Allocation>>)>,
    queries: Vec<Step>,
}

/// The memory behind a buffer that is still there.
fn live(binding: &Weak<memory::Backing>) -> Resolve<Arc<memory::Allocation>> {
    let binding = binding.upgrade().filter(|b| b.memory.live());
    Ok(binding.ok_or(Error::StaleObject)?.memory.clone())
}

impl RecordedState {
    fn resolve(&self, counter: Option<Arc<Counter>>) -> Resolve<ResolvedState> {
        let pipeline = self.pipeline.upgrade().ok_or(Error::StaleObject)?;
        let mut vbs = SmallList::with_capacity(pipeline.bindings.len());
        for &binding in &pipeline.bindings {
            let vb = self.vbs.get(binding.binding as usize);
            let vb = vb.and_then(Option::as_ref).ok_or(Error::StaleObject)?;
            vbs.push((binding, live(&vb.binding)?, vb.offset, vb.end));
        }
        let index = match &self.index {
            Some((buffer, start, end, width)) => Some((live(buffer)?, *start, *end, *width)),
            None => None,
        };
        Ok(ResolvedState {
            pipeline,
            vbs,
            index,
            counter,
        })
    }
}

impl RecordedPass {
    pub(crate) fn clear_count(&self) -> usize {
        self.depth_clears.len()
    }

    #[cfg(test)]
    pub(crate) fn attachment_accesses(&self) -> Resolve<Vec<Access>> {
        let mut accesses =
            Vec::with_capacity(self.colors.len() + usize::from(self.depth.is_some()));
        let mut add = |image: Arc<image::Binding>, stage, load| {
            let id = Arc::as_ptr(&image.backing.memory) as u64;
            accesses.push(Access {
                allocation: id,
                reservation: id,
                bytes: image.range(),
                image: None,
                stage,
                mode: if load { Mode::ReadWrite } else { Mode::Write },
                owner: Some(0),
            });
        };
        for c in self.colors.iter().flatten() {
            add(
                c.target.resolve()?,
                Stage::ColorOutput,
                c.load_op == abi::LOAD_OP_LOAD,
            );
        }
        if let Some(d) = &self.depth {
            add(
                d.target.resolve()?,
                Stage::DepthStencil,
                d.load_op == abi::LOAD_OP_LOAD || d.stencil_load_op == abi::LOAD_OP_LOAD,
            );
        }
        Ok(accesses)
    }

    /// What a submission needs. Without `uses` the draws count nothing.
    pub(crate) fn resolve(&self, mut uses: Option<&mut Uses>) -> Resolve<Box<ResolvedPass>> {
        let mut colors = SmallList::with_capacity(self.colors.len());
        for c in &self.colors {
            colors.push(match c {
                Some(c) => Some((c.target.resolve()?, c.load_op, c.clear)),
                None => None,
            });
        }
        let depth = if let Some(d) = &self.depth {
            Some((
                d.target.resolve()?,
                d.load_op,
                d.stencil_load_op,
                d.clear_depth,
                d.clear_stencil,
            ))
        } else {
            None
        };
        // The images can be larger than the pass.
        let samples = self.samples.unwrap_or(vk::SampleCountFlags::TYPE_1);
        let fits = |image: &image::Binding| {
            image.samples == samples && (0..2).all(|i| image.size[i] >= self.size[i])
        };
        if !colors.iter().flatten().all(|(c, ..)| fits(c))
            || !depth.as_ref().is_none_or(|(z, ..)| fits(z))
        {
            return Err(Error::InvalidRange);
        }
        let inputs = self
            .inputs
            .iter()
            .map(|entry| entry.as_ref().map(rendering::Target::resolve).transpose())
            .collect::<Resolve<Vec<_>>>()?;
        let drawn = &self.drawn;
        let mut states = SmallList::with_capacity(drawn.states.len());
        for entry in &drawn.states {
            states.push(match entry {
                Entry::Clear(clear) => ResolvedEntry::Clear(*clear),
                Entry::Draws(state) => {
                    let counter = match (&state.query, uses.as_deref_mut()) {
                        (Some(query), Some(uses)) => Some(uses.counter(query)?),
                        _ => None,
                    };
                    let state = state.resolve(counter)?;
                    if state.pipeline.samples != samples {
                        return Err(Error::InvalidRange);
                    }
                    ResolvedEntry::Draws(Box::new(state))
                }
            });
        }
        let pipeline = |lists: &RecordedLists| match states.get(lists.state as usize) {
            Some(ResolvedEntry::Draws(state)) => Some(&state.pipeline),
            // A secondary command buffer had these for draws outside of the pass.
            _ => None,
        };
        let mut counts = [0; 2];
        for p in drawn.lists.iter().filter_map(pipeline) {
            let info = &p.program.info;
            counts[0] += info.ubo_count as usize + p.program.buffers.len();
            counts[1] += info.sampler_count as usize;
        }
        let mut lists = SmallList::with_capacity(drawn.lists.len());
        let mut buffers = Buffers::with_capacity(counts[0]);
        let mut textures = SmallList::with_capacity(counts[1]);
        for of in &drawn.lists {
            let Some(p) = pipeline(of) else {
                lists.push(ResolvedLists::default());
                continue;
            };
            let start = [buffers.all.len(), textures.len()];
            let own = &drawn.sets[of.sets.start as usize..of.sets.end as usize];
            let bound = |i: usize| own.iter().find(|(j, _)| *j as usize == i).map(|(_, b)| b);
            let mut sets = Sets::lock(p.sets, &p.layout, bound)?;
            let pinfo = &p.program.info;
            let far = &p.program.buffers;
            let near = pinfo.ubos[..pinfo.ubo_count as usize].iter();
            let near = near.map(|u| (u.set, u.binding, true));
            let far = far.iter().map(|b| (b.set, b.binding, b.uniform != 0));
            for (set, binding, uniform) in near.chain(far) {
                if set == abi::PUSH_SET {
                    continue;
                }
                buffers.push(set, binding, sets.buffer(set, binding, uniform)?);
            }
            for s in &pinfo.samplers[..pinfo.sampler_count as usize] {
                textures.push(sets.texture(s, |view| {
                    let target = inputs
                        .get(s.smp_binding as usize)
                        .and_then(Option::as_ref)
                        .ok_or(Error::StaleObject)?;
                    let image = view.input_attachment(p.device);
                    let image = image.map_err(|_| Error::StaleObject)?;
                    // The view can be another one than that of the framebuffer.
                    let (own, other) = (&image.backing, &target.backing);
                    if !Arc::ptr_eq(&own.memory, &other.memory) || own.offset != other.offset {
                        return Err(Error::InvalidRange);
                    }
                    Ok(image)
                })?);
            }
            drop(sets);
            lists.push(ResolvedLists {
                buffers: start[0]..buffers.all.len(),
                textures: start[1]..textures.len(),
            });
        }
        let mut indirect = Vec::with_capacity(drawn.indirect.len());
        for (step, place) in &drawn.indirect {
            indirect.push((*step, place.resolve()?));
        }
        let mut queries = Vec::new();
        for query in &self.queries {
            match uses.as_deref_mut() {
                Some(uses) => queries.push(uses.end(query)?),
                None if query.live() => (),
                None => return Err(Error::StaleObject),
            }
        }
        Ok(Box::new(ResolvedPass {
            tile_resolve: self.tile_resolve,
            size: self.size,
            samples,
            colors,
            depth,
            depth_clears: self.depth_clears.clone(),
            drawn: drawn.clone(),
            states,
            lists,
            buffers,
            textures,
            indirect,
            queries,
        }))
    }
}

impl ResolvedPass {
    pub(crate) fn draw_count(&self) -> usize {
        let more = self.indirect.iter().map(|(_, place)| place.draws as usize);
        self.drawn.steps.len() - self.indirect.len() + more.sum::<usize>()
    }

    pub(crate) fn is_indirect(&self) -> bool {
        !self.indirect.is_empty()
    }

    /// The draws and clears of the pass. The numbers of indirect draws are read here.
    fn steps(
        &self,
        read: impl Fn(&memory::Allocation, u64, &mut [u8]) -> Resolve<()>,
    ) -> Resolve<Numbered<'_>> {
        let recorded = &self.drawn.steps;
        if self.indirect.is_empty() {
            return Ok(Numbered {
                steps: Cow::Borrowed(recorded),
                clears: Cow::Borrowed(&self.depth_clears),
                splits: Cow::Borrowed(&self.drawn.splits),
            });
        }
        let mut steps = Vec::with_capacity(self.draw_count());
        // The clears refer to what has been recorded. An indirect draw can stand
        // for any number of draws.
        let mut clears = self.depth_clears.clone();
        let mut splits = self.drawn.splits.clone();
        let mut next = clears.iter_mut().peekable();
        let mut parts = splits.iter_mut().peekable();
        let mut indirect = self.indirect.iter().peekable();
        for (place, step) in (0..).zip(recorded) {
            while let Some(clear) = next.next_if(|c| c.before_draw <= place) {
                clear.before_draw = steps.len() as u32;
            }
            while let Some(split) = parts.next_if(|s| s.step <= place) {
                split.step = steps.len() as u32;
            }
            match indirect.next_if(|(step, _)| *step == place) {
                Some((_, place)) => place.numbers(&read, |n| steps.push(n.of(*step)))?,
                None => steps.push(*step),
            }
        }
        for clear in next {
            clear.before_draw = steps.len() as u32;
        }
        for split in parts {
            split.step = steps.len() as u32;
        }
        Ok(Numbered {
            steps: Cow::Owned(steps),
            clears: Cow::Owned(clears),
            splits: Cow::Owned(splits),
        })
    }

    #[cfg(test)]
    pub(in crate::device) fn depth_clears(&self) -> &[abi::DepthClear] {
        &self.depth_clears
    }

    /// Where the colors go, and their size.
    #[cfg(test)]
    pub(in crate::device) fn targets(&self) -> Vec<(u64, [u32; 2])> {
        let target = |(image, ..): &ResolvedColor| (image.backing.offset, image.size);
        self.colors.iter().flatten().map(target).collect()
    }

    /// The numbers of the state, the lists and the push constants of each draw.
    #[cfg(test)]
    pub(in crate::device) fn parts(&self) -> Vec<[u32; 3]> {
        let all = self.steps(memory::Allocation::read).unwrap();
        let parts = |step: &abi::Step| [step.state, step.lists, step.push];
        all.steps.iter().map(parts).collect()
    }

    /// For each draw the number of what commands can change.
    #[cfg(test)]
    pub(in crate::device) fn numbers(&self) -> Vec<u32> {
        let all = self.steps(memory::Allocation::read).unwrap();
        all.steps.iter().map(|step| step.dynamic).collect()
    }

    /// The viewports and scissors of the draws, those that follow each other once.
    #[cfg(test)]
    pub(in crate::device) fn draw_rectangles(&self) -> Vec<([f32; 4], [i32; 4])> {
        let numbers = self.drawn.numbers.iter();
        numbers.map(|of| (of.viewport, of.scissor)).collect()
    }

    /// Where the images start that the draws read.
    #[cfg(test)]
    pub(in crate::device) fn read_offsets(&self) -> Vec<u64> {
        let textures = self.textures.iter();
        textures
            .map(|t| t.describe().unwrap().mip_offsets[0])
            .collect()
    }

    /// Everything that the draws read, besides what is in `buffers`.
    fn reads(&self) -> impl Iterator<Item = (&Arc<memory::Allocation>, Range<u64>)> {
        let states = self.states.iter().filter_map(|entry| match entry {
            ResolvedEntry::Draws(state) => Some(state),
            ResolvedEntry::Clear(_) => None,
        });
        let vertices = states.flat_map(|state| {
            let indices = state.index.iter();
            let indices = indices.map(|(memory, start, end, _)| (memory, *start..*end));
            let vbs = state.vbs.iter();
            let vertices = vbs.map(|(_, memory, start, end)| (memory, *start..*end));
            vertices.chain(indices)
        });
        let textures = self.textures.iter().map(|t| (t.memory(), t.range()));
        let numbers = self.indirect.iter().flat_map(|(_, place)| {
            let counter = place.counter.iter().map(|(memory, _)| memory);
            let both = std::iter::once(&place.buffer).chain(counter);
            both.map(|memory| (memory, 0..u64::MAX))
        });
        vertices.chain(textures).chain(numbers)
    }

    /// All memory that the draws read.
    fn memories(&self) -> impl Iterator<Item = &Arc<memory::Allocation>> {
        let others = self.reads().map(|(memory, _)| memory);
        self.buffers.memories.iter().chain(others)
    }

    /// Begin with a clear of an image in front of the pass, if that is the same
    /// as to carry it out before.
    pub(crate) fn start_with(&mut self, clear: &ResolvedClear) -> bool {
        let same = |image: &image::Binding| {
            let own = &clear.image;
            Arc::ptr_eq(&image.backing.memory, &own.backing.memory)
                && image.backing.offset == clear.offset
                && image.size == clear.size
                && image.stride as u32 == clear.stride
                && image.samples == own.samples
        };
        // Draws that read the image need what the clear writes to it.
        let cleared = clear.access().bytes;
        let own = &clear.image.backing.memory;
        let read = self.buffers.overlap(own, &cleared)
            || (self.reads())
                .any(|(memory, range)| Arc::ptr_eq(memory, own) && overlap(&range, &cleared));
        if read {
            return false;
        }
        let begins = |load: &mut u32| match *load {
            abi::LOAD_OP_LOAD => {
                *load = abi::LOAD_OP_CLEAR;
                true
            }
            // The pass writes to all of it, or nobody asks what was there.
            _ => false,
        };
        match clear.to {
            ClearTo::Color(format, words) => {
                let mut colors = self.colors.iter_mut().flatten();
                let own = colors.find(|(image, ..)| same(image));
                let Some((_, load, value)) = own.filter(|(image, ..)| image.format == format)
                else {
                    return false;
                };
                if begins(load) {
                    *value = words;
                }
                true
            }
            ClearTo::Depth { depth, stencil } => {
                let own = self.depth.as_mut().filter(|(image, ..)| same(image));
                let own = own.filter(|(image, ..)| image.format == clear.image.format);
                let Some((_, load, stencil_load, z, s)) = own else {
                    return false;
                };
                if let Some(depth) = depth
                    && begins(load)
                {
                    *z = depth;
                }
                if let Some(stencil) = stencil
                    && begins(stencil_load)
                {
                    *s = stencil;
                }
                true
            }
        }
    }

    pub(crate) fn belongs_to(&self, render: &Arc<Render>) -> bool {
        let ok =
            |m: &Arc<memory::Allocation>| m.render.as_ref().is_some_and(|r| Arc::ptr_eq(r, render));
        let mut colors = self.colors.iter().flatten();
        colors.all(|(c, ..)| ok(&c.backing.memory))
            && self
                .depth
                .as_ref()
                .is_none_or(|(z, ..)| ok(&z.backing.memory))
            && self.memories().all(ok)
    }

    pub(in crate::device) fn tile_destination<'a>(
        &self,
        next: &'a ResolvedBlit,
    ) -> Option<&'a image::Binding> {
        let uid = self.tile_resolve?;
        if self.colors.len() != 1 {
            return None;
        }
        let (src, ..) = self.colors.first()?.as_ref()?;
        let dst = &*next.dst;
        let whole = [0, 0, src.size[0] as i32, src.size[1] as i32];
        let aliases = |memory: &Arc<memory::Allocation>| Arc::ptr_eq(memory, &dst.backing.memory);
        // The core has to know that there is something to resolve.
        let plain = |entry: &ResolvedEntry| match entry {
            ResolvedEntry::Draws(state) => state.counter.is_none(),
            ResolvedEntry::Clear(_) => false,
        };
        if self.drawn.steps.is_empty()
            || !self.drawn.splits.is_empty()
            || self.is_indirect()
            || !self.states.iter().all(plain)
            || next.mix != Some(Mix::Samples)
            || [next.src_rect, next.dst_rect] != [whole; 2]
            || dst.uid != uid
            || !Arc::ptr_eq(&next.src, src)
            || !resolve_fits(src, dst, None)
            || aliases(&src.backing.memory)
            || self
                .depth
                .as_ref()
                .is_some_and(|(z, ..)| aliases(&z.backing.memory))
            || self.memories().any(aliases)
        {
            return None;
        }
        Some(dst)
    }

    /// True only on an acknowledged single-job write to the adjacent resolve.
    pub(crate) fn execute(
        &self,
        session: &Session,
        submit_id: u64,
        next: Option<&ResolvedBlit>,
    ) -> Resolve<bool> {
        let dst = next.and_then(|r| self.tile_destination(r));
        let all = self.steps(|memory, at, out| session.read(memory, at, out))?;
        let mut resolved = false;
        let end = Split {
            step: all.steps.len() as u32,
            clear: all.clears.len() as u32,
        };
        let mut from = Split::START;
        for (part, &to) in all.splits.iter().chain([&end]).enumerate() {
            if part != 0 && from == to {
                continue;
            }
            let steps = &all.steps[from.step as usize..to.step as usize];
            let clears = &all.clears[from.clear as usize..to.clear as usize];
            let moved: Vec<_>;
            let clears = match from.step {
                0 => clears,
                start => {
                    let clears = clears.iter().map(|c| abi::DepthClear {
                        before_draw: c.before_draw - start,
                        ..*c
                    });
                    moved = clears.collect();
                    &moved
                }
            };
            let submit = |pass: &abi::Steps| session.submit(pass);
            resolved = self.describe(steps, clears, part != 0, submit_id, dst, submit)?;
            from = to;
        }
        for query in &self.queries {
            query.run()?;
        }
        if let Some((img, ..)) = &self.depth {
            img.written();
        }
        for (img, ..) in self.colors.iter().flatten() {
            img.written();
        }
        if resolved {
            dst.ok_or(Error::DeviceLost)?.written();
        }
        Ok(resolved)
    }

    /// The pass with a whole description for each draw.
    #[cfg(test)]
    pub(in crate::device) fn with_pass_desc<T>(
        &self,
        submit_id: u64,
        submit: impl FnOnce(&abi::PassDesc, Option<&[abi::Coverage4]>) -> Resolve<T>,
    ) -> Resolve<T> {
        let Numbered { steps, clears, .. } = self.steps(memory::Allocation::read)?;
        self.describe(&steps, &clears, false, submit_id, None, |pass| {
            // SAFETY: the arrays that `describe` has made for this call.
            let (desc, states, lists) = unsafe {
                let desc = *pass.pass;
                (
                    desc,
                    items(desc.draws, desc.draw_count).unwrap(),
                    items(pass.lists, pass.list_count).unwrap(),
                )
            };
            let coverage: Option<Vec<_>> = (!pass.coverage.is_null()).then(|| {
                let of = |step: &abi::Step| unsafe { *pass.coverage.add(step.state as usize) };
                steps.iter().map(of).collect()
            });
            let draw = |step: &abi::Step| {
                let state = states[step.state as usize];
                let own = lists.get(step.lists as usize);
                let own = own.filter(|_| !state.program.is_null());
                let state = match own {
                    Some(_) => with_numbers(state, &self.drawn.numbers[step.dynamic as usize]),
                    None => state,
                };
                abi::DrawDesc {
                    ubos: own.map_or(ptr::null(), |l| l.ubos),
                    ubo_count: own.map_or(0, |l| l.ubo_count),
                    textures: own.map_or(ptr::null(), |l| l.textures),
                    texture_count: own.map_or(0, |l| l.texture_count),
                    count: step.count,
                    instances: step.instances,
                    first: step.first,
                    vertex_offset: step.vertex_offset,
                    first_instance: step.first_instance,
                    ..state
                }
            };
            let draws: Vec<_> = steps.iter().map(draw).collect();
            let whole = abi::PassDesc {
                draws: draws.as_ptr(),
                draw_count: draws.len() as u32,
                ..desc
            };
            submit(&whole, coverage.as_deref())
        })
    }

    /// All arrays live until `submit` returns. The pass goes on with what is in the images
    /// if it is `resumed`.
    fn describe<T>(
        &self,
        steps: &[abi::Step],
        clears: &[abi::DepthClear],
        resumed: bool,
        submit_id: u64,
        resolve: Option<&image::Binding>,
        submit: impl FnOnce(&abi::Steps) -> Resolve<T>,
    ) -> Resolve<T> {
        let mut colors: InlineVec<abi::ColorAttachment, 2> = InlineVec::with_cap(self.colors.len());
        let mut words: InlineVec<[u32; 4], 2> = InlineVec::with_cap(self.colors.len());
        for color in self.colors.iter() {
            let (color, clear) = match color {
                Some((img, op, clear)) => {
                    let op = self::load(resumed, *op);
                    (color_attachment(img, op, *clear), *clear)
                }
                None => (NO_COLOR, [0; 4]),
            };
            colors.push(color);
            words.push(clear);
        }
        let depth = match &self.depth {
            Some((image, load, stencil_load, clear, stencil)) => {
                let format = image::depth_code(image.format).ok_or(Error::InvalidRange)?;
                // Partial passes request LOAD on every bound aspect. Most formats have
                // no stencil, including when a later subpass resumes the pass.
                let (stencil_load_op, clear_stencil) = match image.format {
                    vk::Format::D24_UNORM_S8_UINT => (self::load(resumed, *stencil_load), *stencil),
                    _ => (abi::LOAD_OP_DONT_CARE, 0),
                };
                Some(abi::DepthAttachment {
                    bo: image.backing.memory.bo,
                    offset: image.backing.offset,
                    stride: image.stride as u32,
                    load_op: self::load(resumed, *load),
                    stencil_load_op,
                    clear_depth: *clear,
                    clear_stencil,
                    format,
                    reserved: [0; 2],
                })
            }
            None => None,
        };
        let mut textures: InlineVec<abi::BoundTexture, 8> =
            InlineVec::with_cap(self.textures.len());
        for texture in self.textures.iter() {
            textures.push(texture.describe()?);
        }
        let mut lists: InlineVec<abi::Lists, 4> = InlineVec::with_cap(self.lists.len());
        for own in self.lists.iter() {
            let ResolvedLists {
                buffers: of_buffers,
                textures: of_textures,
            } = own.clone();
            lists.push(abi::Lists {
                ubo_count: of_buffers.len() as u32,
                texture_count: of_textures.len() as u32,
                ubos: self.buffers.all.as_slice()[of_buffers].as_ptr(),
                textures: textures.as_slice()[of_textures].as_ptr(),
            });
        }
        let mut states: InlineVec<abi::DrawDesc, 4> = InlineVec::with_cap(self.states.len());
        for entry in self.states.iter() {
            states.push(match entry {
                ResolvedEntry::Clear(clear) => clear.describe(),
                ResolvedEntry::Draws(state) => state.describe(),
            });
        }
        let several = self.samples == vk::SampleCountFlags::TYPE_4;
        let coverage: Vec<abi::Coverage4> = match several {
            false => Vec::new(),
            true => {
                let whole = abi::Coverage4 {
                    mask: 0xf,
                    alpha_to_coverage: 0,
                };
                let of = |entry: &ResolvedEntry| match entry {
                    ResolvedEntry::Draws(state) => state.pipeline.coverage,
                    ResolvedEntry::Clear(_) => whole,
                };
                self.states.iter().map(of).collect()
            }
        };
        let counter = |entry: &ResolvedEntry| match entry {
            ResolvedEntry::Draws(state) => state.counter.as_ref().map(|c| c.raw),
            ResolvedEntry::Clear(_) => None,
        };
        let counters: Vec<Token> = match self.states.iter().any(|e| counter(e).is_some()) {
            true => {
                let raw = |entry| counter(entry).unwrap_or(ptr::null_mut());
                self.states.iter().map(raw).collect()
            }
            false => Vec::new(),
        };
        let resolve = resolve.map(|image| {
            let kept = abi::LOAD_OP_DONT_CARE;
            color_attachment(image, kept, [0; 4])
        });
        // All buffers of the states, if one of these has more than its description.
        let buffers: Vec<Vec<abi::BoundVb>> = match self.states.iter().any(ResolvedEntry::overflows)
        {
            true => self.states.iter().map(ResolvedEntry::buffers).collect(),
            false => Vec::new(),
        };
        let vertices: Vec<_> = (buffers.iter().zip(self.states.iter()))
            .map(|(vbs, entry)| {
                let attrs = entry.attributes();
                abi::VertexLists {
                    vbs: start(vbs),
                    attrs: start(attrs),
                    vb_count: vbs.len() as u32,
                    attr_count: attrs.len() as u32,
                }
            })
            .collect();
        let pass = abi::PassDesc {
            submit_id,
            width: self.size[0],
            height: self.size[1],
            color_count: colors.len() as u32,
            draw_count: states.len() as u32,
            colors: start(colors.as_slice()),
            depth: depth.as_ref().map_or(ptr::null(), ptr::from_ref),
            draws: start(states.as_slice()),
        };
        submit(&abi::Steps {
            pass: &pass,
            steps: start(steps),
            lists: start(lists.as_slice()),
            push: start(&self.drawn.push),
            step_count: steps.len() as u32,
            list_count: lists.len() as u32,
            push_bytes: self.drawn.push.len() as u32,
            clear_count: clears.len() as u32,
            // An empty pass has several samples as well.
            coverage: match several {
                true => coverage.as_ptr(),
                false => ptr::null(),
            },
            counters: start(&counters),
            clears: start(clears),
            colors: start(words.as_slice()),
            resolve: resolve.as_ref().map_or(ptr::null(), ptr::from_ref),
            vertices: start(&vertices),
            dynamics: start(&self.drawn.numbers),
            dynamic_count: self.drawn.numbers.len() as u32,
        })
    }
}

/// Where the items are, null if there is none.
fn start<T>(items: &[T]) -> *const T {
    match items.is_empty() {
        true => ptr::null(),
        false => items.as_ptr(),
    }
}

/// What a part of a pass does with an image at its start.
fn load(resumed: bool, op: u32) -> u32 {
    if resumed { abi::LOAD_OP_LOAD } else { op }
}

/// For a slot that is empty.
const NO_COLOR: abi::ColorAttachment = abi::ColorAttachment {
    bo: ptr::null_mut(),
    offset: 0,
    width: 0,
    height: 0,
    stride: 0,
    format: 0,
    load_op: abi::LOAD_OP_DONT_CARE,
    clear_rgba: [0; 4],
    image_uid: 0,
};

fn color_attachment(image: &image::Binding, load_op: u32, clear: [u32; 4]) -> abi::ColorAttachment {
    abi::ColorAttachment {
        bo: image.backing.memory.bo,
        offset: image.backing.offset,
        width: image.size[0],
        height: image.size[1],
        stride: image.stride as u32,
        format: image.format.as_raw() as u32,
        load_op,
        clear_rgba: clear_bytes(clear),
        image_uid: image.uid,
    }
}

impl InlineClear {
    /// The core takes a clear between draws as a state without a program.
    fn describe(&self) -> abi::DrawDesc {
        let mut desc = abi::DrawDesc {
            topology: INLINE_CLEAR_TOPOLOGY,
            depth_range: [self.depth.unwrap_or(1.0), 1.0],
            depth_write: u32::from(self.depth.is_some()),
            scissor: self.rect.map(|v| v as i32),
            stencil_test: u32::from(self.stencil.is_some()),
            stencil: abi::StencilDesc {
                reference: self.stencil.unwrap_or(0),
                write_mask: 0xff,
                ..abi::StencilDesc::default()
            },
            ..abi::DrawDesc::default()
        };
        if let Some((slot, words)) = self.color {
            let [r, g, b, a] = clear_bytes(words);
            desc.blend_count = 1;
            desc.blends[0] = abi::BlendDesc {
                enable: abi::CLEAR_WORDS,
                src_rgb: r,
                dst_rgb: g,
                op_rgb: b,
                src_a: a,
                dst_a: slot as u8,
                op_a: 0,
                mask: 0xf,
            };
            desc.blend_constants = words.map(f32::from_bits);
        }
        desc
    }
}

impl ResolvedEntry {
    /// Whether its vertices have more buffers or attributes than a description.
    fn overflows(&self) -> bool {
        let Self::Draws(state) = self else {
            return false;
        };
        state.vbs.len() > abi::MAX_VERTEX_BINDINGS
            || self.attributes().len() > abi::MAX_VERTEX_ATTRS
    }

    fn buffers(&self) -> Vec<abi::BoundVb> {
        match self {
            Self::Draws(state) => state.buffers().collect(),
            Self::Clear(_) => Vec::new(),
        }
    }

    fn attributes(&self) -> &[abi::VertexAttr] {
        match self {
            Self::Draws(state) => &state.pipeline.attrs,
            Self::Clear(_) => &[],
        }
    }
}

impl ResolvedState {
    fn buffers(&self) -> impl Iterator<Item = abi::BoundVb> + '_ {
        let describe =
            |(binding, memory, offset, end): &(BindingInfo, Arc<memory::Allocation>, u64, u64)| {
                abi::BoundVb {
                    binding: binding.binding,
                    stride: binding.stride,
                    rate: binding.rate,
                    divisor: binding.divisor,
                    bo: memory.bo,
                    offset: *offset,
                    end: *end,
                }
            };
        self.vbs.iter().map(describe)
    }

    fn describe(&self) -> abi::DrawDesc {
        let p = &self.pipeline;
        let attrs = &p.attrs[..p.attrs.len().min(abi::MAX_VERTEX_ATTRS)];
        let mut desc = abi::DrawDesc {
            program: p.program.raw,
            vb_count: self.vbs.len().min(abi::MAX_VERTEX_BINDINGS) as u32,
            attr_count: attrs.len() as u32,
            topology: p.topology,
            primitive_restart: u32::from(p.primitive_restart),
            cull_mode: p.cull_mode,
            front_face: p.front_face,
            depth_test: u32::from(p.depth_test),
            depth_write: u32::from(p.depth_write),
            depth_compare: p.depth_compare,
            depth_bias_enable: u32::from(!matches!(p.depth_bias, Bias::None)),
            stencil_test: u32::from(p.stencil_test),
            stencil: p.stencil,
            stencil_back: p.stencil_back,
            blend_count: p.blends.len() as u32,
            ..abi::DrawDesc::default()
        };
        for (to, buffer) in desc.vbs.iter_mut().zip(self.buffers()) {
            *to = buffer;
        }
        desc.attrs[..attrs.len()].copy_from_slice(attrs);
        desc.blends[..p.blends.len()].copy_from_slice(&p.blends);
        if let Some((memory, start, end, width)) = &self.index {
            desc.ib_bo = memory.bo;
            (desc.ib_offset, desc.ib_end, desc.index_width) = (*start, *end, *width);
        }
        desc
    }
}

/// The description of a draw that has the numbers as well.
#[cfg(test)]
fn with_numbers(state: abi::DrawDesc, of: &abi::Dynamic) -> abi::DrawDesc {
    let stencil = |desc: abi::StencilDesc, of: abi::StencilNumbers| abi::StencilDesc {
        compare_mask: of.compare_mask,
        write_mask: of.write_mask,
        reference: of.reference,
        ..desc
    };
    let [constant, slope, _] = of.depth_bias;
    abi::DrawDesc {
        viewport: of.viewport,
        depth_range: of.depth_range,
        scissor: of.scissor,
        depth_bias: [constant, slope],
        blend_constants: of.blend_constants,
        stencil: stencil(state.stencil, of.stencil[0]),
        stencil_back: stencil(state.stencil_back, of.stencil[1]),
        ..state
    }
}
