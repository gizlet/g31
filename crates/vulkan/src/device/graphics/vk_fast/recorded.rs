//! What a command buffer records for a pass. Draws often have most of their
//! state in common, so each is only a few numbers. Some of them name entries of
//! tables, where that state is once.
use super::*;

/// How often the state of a command buffer has changed, so that a draw can tell
/// whether it has that of the one before.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(in crate::device) struct Changes {
    /// Of anything that is not named here.
    pub(in crate::device) state: u64,
    pub(in crate::device) sets: u64,
}

/// Entries of a table that a draw is compared with, so that programs can take
/// turns between a few states.
const RECENT: usize = 8;

pub(in crate::device) struct ColorTarget {
    pub target: rendering::Target,
    pub load_op: u32,
    pub clear: [u32; 4],
}

pub(in crate::device) struct DepthTarget {
    pub target: rendering::Target,
    pub load_op: u32,
    pub stencil_load_op: u32,
    pub clear_depth: f32,
    pub clear_stencil: u8,
}

#[derive(Clone)]
pub(super) struct RecordedVb {
    pub binding: Weak<memory::Backing>,
    pub offset: u64,
    pub end: u64,
}

/// All that a draw has besides its numbers, push constants and descriptors.
#[derive(Clone)]
pub(super) struct RecordedState {
    pub pipeline: Weak<VkPipeline>,
    pub vbs: [Option<RecordedVb>; abi::MAX_VERTEX_INPUTS],
    pub index: Option<(Weak<memory::Backing>, u64, u64, u32)>,
    pub viewport: ([f32; 4], [f32; 2]),
    pub scissor: [i32; 4],
    pub depth_bias: Option<[f32; 3]>,
    pub line_width: f32,
    pub blend_constants: [f32; 4],
    pub stencil: abi::StencilDesc,
    pub stencil_back: abi::StencilDesc,
    pub query: Option<Arc<Begun>>,
}

#[derive(Clone)]
pub(super) enum Entry {
    Draws(Box<RecordedState>),
    Clear(InlineClear),
}

/// The sets of some draws with one pipeline.
#[derive(Clone)]
pub(super) struct RecordedLists {
    /// The number of a state with that pipeline.
    pub state: u32,
    /// Where its sets are in the list of all.
    pub sets: std::ops::Range<u32>,
}

/// The draws and clears of a pass in their order.
#[derive(Default)]
pub(super) struct Drawn {
    pub steps: Vec<abi::Step>,
    pub states: Vec<Entry>,
    pub lists: Vec<RecordedLists>,
    /// Sets with their numbers in the layout.
    pub sets: Vec<(u32, binding::Bound)>,
    pub push: Vec<u8>,
    /// Draws whose numbers are in buffers, with the numbers of their steps.
    pub indirect: Vec<(u32, Place<Weak<memory::Backing>>)>,
    /// Where the pass is split, so that shaders find in memory what it has drawn up to
    /// there.
    pub splits: Vec<Split>,
    last: Option<Last>,
}

/// How many steps and clears of depths there are before the place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::device) struct Split {
    pub step: u32,
    pub clear: u32,
}

impl Split {
    pub const START: Self = Self { step: 0, clear: 0 };
}

/// What the command buffer looked like at the last draw.
#[derive(Clone, Copy)]
struct Last {
    changes: Changes,
    indexed: bool,
    /// What has been written to the push constants up to then, and how many
    /// bytes of them the draws get.
    pushed: u64,
    bytes: usize,
    step: abi::Step,
}

/// What a draw takes from the state of its command buffer.
struct Captured<'a> {
    pipeline: &'a Arc<VkPipeline>,
    vbs: [Option<&'a Input>; abi::MAX_VERTEX_INPUTS],
    index: Option<&'a (Input, u32)>,
    viewport: ([f32; 4], [f32; 2]),
    scissor: [i32; 4],
    depth_bias: Option<[f32; 3]>,
    line_width: f32,
    blend_constants: [f32; 4],
    stencil: abi::StencilDesc,
    stencil_back: abi::StencilDesc,
    query: Option<&'a Arc<Begun>>,
}

impl Captured<'_> {
    fn is(&self, state: &RecordedState) -> bool {
        let buffer = |a: &Input, b: &RecordedVb| {
            a.binding.ptr_eq(&b.binding) && (a.offset, a.end) == (b.offset, b.end)
        };
        let index = |(input, width): &(Input, u32), b: &(Weak<memory::Backing>, u64, u64, u32)| {
            input.binding.ptr_eq(&b.0) && (input.offset, input.end, *width) == (b.1, b.2, b.3)
        };
        std::ptr::eq(Arc::as_ptr(self.pipeline), state.pipeline.as_ptr())
            && self.viewport == state.viewport
            && self.scissor == state.scissor
            && self.depth_bias == state.depth_bias
            && self.line_width == state.line_width
            && self.blend_constants == state.blend_constants
            && self.stencil == state.stencil
            && self.stencil_back == state.stencil_back
            && both(&self.query, &state.query, |a, b| Arc::ptr_eq(a, b))
            && both(&self.index, &state.index, |a, b| index(a, b))
            && (self.vbs.iter().zip(&state.vbs)).all(|(a, b)| both(a, b, |a, b| buffer(a, b)))
    }

    fn keep(self) -> RecordedState {
        RecordedState {
            pipeline: Arc::downgrade(self.pipeline),
            vbs: self.vbs.map(|input| {
                input.map(|input| RecordedVb {
                    binding: input.binding.clone(),
                    offset: input.offset,
                    end: input.end,
                })
            }),
            index: self
                .index
                .map(|(input, width)| (input.binding.clone(), input.offset, input.end, *width)),
            viewport: self.viewport,
            scissor: self.scissor,
            depth_bias: self.depth_bias,
            line_width: self.line_width,
            blend_constants: self.blend_constants,
            stencil: self.stencil,
            stencil_back: self.stencil_back,
            query: self.query.cloned(),
        }
    }
}

/// Whether there is neither, or `same` says that they are.
fn both<A, B>(a: &Option<A>, b: &Option<B>, same: impl FnOnce(&A, &B) -> bool) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => same(a, b),
        _ => false,
    }
}

impl Drawn {
    /// The number of a state, which may be one of the last ones.
    fn state(&mut self, captured: Captured<'_>) -> u32 {
        let recent = self.states.iter().enumerate().rev().take(RECENT);
        let same = |(_, entry): &(usize, &Entry)| match entry {
            Entry::Draws(state) => captured.is(state),
            Entry::Clear(_) => false,
        };
        if let Some((number, _)) = recent.into_iter().find(same) {
            return number as u32;
        }
        let state = Box::new(captured.keep());
        self.states.push(Entry::Draws(state));
        self.states.len() as u32 - 1
    }

    /// The number of the sets that a pipeline reads.
    fn lists(&mut self, p: &Arc<VkPipeline>, state: u32, sets: &[Option<binding::Bound>]) -> u32 {
        let used = || {
            let used = (0u32..).zip(sets).filter(|(i, _)| p.sets & 1 << i != 0);
            used.filter_map(|(i, set)| Some((i, set.as_ref()?)))
        };
        let pipeline = |lists: &RecordedLists| match &self.states[lists.state as usize] {
            Entry::Draws(state) => std::ptr::eq(state.pipeline.as_ptr(), Arc::as_ptr(p)),
            Entry::Clear(_) => false,
        };
        let recent = self.lists.iter().enumerate().rev().take(RECENT);
        let same = |(_, lists): &(usize, &RecordedLists)| {
            let own = &self.sets[lists.sets.start as usize..lists.sets.end as usize];
            let mut own = own.iter();
            pipeline(lists)
                && used().all(|(i, set)| own.next().is_some_and(|(j, b)| i == *j && set.same(b)))
                && own.next().is_none()
        };
        if let Some((number, _)) = recent.into_iter().find(same) {
            return number as u32;
        }
        let start = self.sets.len() as u32;
        let used: Vec<_> = used().map(|(i, set)| (i, set.clone())).collect();
        self.sets.extend(used);
        let end = self.sets.len() as u32;
        self.lists.push(RecordedLists {
            state,
            sets: start..end,
        });
        self.lists.len() as u32 - 1
    }

    fn clear(&mut self, clear: InlineClear) {
        self.states.push(Entry::Clear(clear));
        self.steps.push(abi::Step {
            state: self.states.len() as u32 - 1,
            ..abi::Step::default()
        });
    }

    fn draw(&mut self, step: abi::Step, arguments: Arguments<Weak<memory::Backing>>) {
        match arguments {
            Arguments::Direct(numbers) => self.steps.push(numbers.of(step)),
            Arguments::Indirect(place) => {
                self.indirect.push((self.steps.len() as u32, *place));
                self.steps.push(step);
            }
        }
    }
}

type Inputs = Vec<Option<rendering::Target>>;

/// What commands know of the pass that they are in, and what they leave there.
/// A secondary command buffer has this before there is any pass.
pub(in crate::device) struct Inside {
    pub(in crate::device) slot: rendering::Slot,
    /// None without any image, until there is a draw.
    samples: Option<vk::SampleCountFlags>,
    /// The number of slots, of which some can be empty.
    colors: usize,
    depth: Option<vk::Format>,
    depth_clears: Vec<abi::DepthClear>,
    drawn: Drawn,
    /// Clears of other layers than the first one, which are all that these get.
    others: Vec<(u32, InlineClear)>,
    queries: Vec<Arc<Begun>>,
    pub(in crate::device) used: bool,
}

impl Inside {
    pub(in crate::device) fn new(
        slot: rendering::Slot,
        samples: Option<vk::SampleCountFlags>,
        colors: usize,
        depth: Option<vk::Format>,
    ) -> Self {
        Self {
            slot,
            samples,
            colors,
            depth,
            depth_clears: Vec::new(),
            drawn: Drawn::default(),
            others: Vec::new(),
            queries: Vec::new(),
            used: false,
        }
    }

    /// Whether the pass of `other` has the same targets.
    fn like(&self, other: &Self) -> bool {
        let samples = self.samples.zip(other.samples);
        self.slot == other.slot
            && samples.is_none_or(|(a, b)| a == b)
            && (self.colors, self.depth) == (other.colors, other.depth)
    }

    /// Whatever shaders read from now on is there, as a barrier inside of the pass asks
    /// for. Only input attachments can be what the pass draws to.
    pub(in crate::device) fn split(&mut self) {
        let here = Split {
            step: self.drawn.steps.len() as u32,
            clear: self.depth_clears.len() as u32,
        };
        // Without anything in front of it, it is the start of the pass that decides.
        if self.slot.reads() && here != Split::START && self.drawn.splits.last() != Some(&here) {
            self.drawn.splits.push(here);
            self.drawn.last = None;
        }
    }

    /// Add what a secondary command buffer has recorded for such a pass. Only
    /// now is it known which part of the targets the pass draws to.
    pub(in crate::device) fn execute(&mut self, other: &Self, area: [u32; 4]) -> Result {
        if !self.like(other) {
            return Err(INVALID);
        }
        let (drawn, theirs) = (&mut self.drawn, &other.drawn);
        if theirs.states.len() + drawn.states.len() > queue::MAX_OPS
            || other.depth_clears.len() + self.depth_clears.len() > abi::MAX_DEPTH_CLEARS
        {
            return Err(OOM);
        }
        let within = |rect: [u32; 4]| {
            let inner = draw::intersection(rect, area) == rect;
            inner.then_some(()).ok_or(INVALID)
        };
        // The numbers that their states get here, and none if the draws are
        // outside.
        let mut states = Vec::with_capacity(theirs.states.len());
        for entry in &theirs.states {
            let entry = match entry {
                Entry::Clear(clear) => {
                    within(clear.rect)?;
                    entry.clone()
                }
                Entry::Draws(state) => {
                    let part = draw::intersection(state.scissor.map(|v| v as u32), area);
                    if part[2] == 0 || part[3] == 0 {
                        states.push(None);
                        continue;
                    }
                    let mut state = state.clone();
                    state.scissor = part.map(|v| v as i32);
                    Entry::Draws(state)
                }
            };
            states.push(Some(drawn.states.len() as u32));
            drawn.states.push(entry);
        }
        let first = [drawn.lists.len(), drawn.sets.len(), drawn.push.len()].map(|n| n as u32);
        drawn.sets.extend(theirs.sets.iter().cloned());
        drawn.push.extend_from_slice(&theirs.push);
        for lists in &theirs.lists {
            // Nobody names those of a pipeline without any draw that is left.
            let state = states[lists.state as usize].unwrap_or(u32::MAX);
            drawn.lists.push(RecordedLists {
                state,
                sets: lists.sets.start + first[1]..lists.sets.end + first[1],
            });
        }
        let mut clears = (0..).zip(&other.depth_clears).peekable();
        let mut indirect = theirs.indirect.iter().peekable();
        let mut splits = theirs.splits.iter().peekable();
        for place in 0..=theirs.steps.len() as u32 {
            let mut split = |cleared: u32, own: usize, drawn: &mut Drawn| {
                let here = |s: &&Split| s.step == place && s.clear == cleared;
                if splits.next_if(here).is_some() {
                    drawn.splits.push(Split {
                        step: drawn.steps.len() as u32,
                        clear: own as u32,
                    });
                }
            };
            while let Some((number, clear)) = clears.next_if(|(_, c)| c.before_draw == place) {
                split(number, self.depth_clears.len(), drawn);
                within(clear.rect)?;
                self.depth_clears.push(abi::DepthClear {
                    before_draw: drawn.steps.len() as u32,
                    ..*clear
                });
            }
            let cleared = clears
                .peek()
                .map_or(other.depth_clears.len() as u32, |c| c.0);
            split(cleared, self.depth_clears.len(), drawn);
            let numbers = indirect.next_if(|(step, _)| *step == place);
            let Some(step) = theirs.steps.get(place as usize) else {
                break;
            };
            let Some(state) = states[step.state as usize] else {
                continue;
            };
            if let Some((_, place)) = numbers {
                let number = drawn.steps.len() as u32;
                drawn.indirect.push((number, place.clone()));
            }
            drawn.steps.push(abi::Step {
                state,
                lists: step.lists + first[0],
                push: step.push + first[2],
                ..*step
            });
        }
        drawn.last = None;
        for (_, clear) in &other.others {
            within(clear.rect)?;
        }
        self.others.extend_from_slice(&other.others);
        self.queries.extend(other.queries.iter().cloned());
        self.samples = self.samples.or(other.samples);
        self.used |= other.used;
        Ok(())
    }

    /// The result of the query is there once this pass is done.
    pub(in crate::device) fn end_query(&mut self, query: Arc<Begun>) {
        self.used = true;
        self.queries.push(query);
    }

    /// Clear parts of a target that has 16 bits of depth and nothing else.
    pub(in crate::device) fn clear_depth(&mut self, rects: &[[u32; 4]], depth: f32) -> Result {
        if self.depth != Some(vk::Format::D16_UNORM)
            || self.samples != Some(vk::SampleCountFlags::TYPE_1)
        {
            return Err(UNSUPPORTED);
        }
        if rects.is_empty()
            || !(0.0..=1.0).contains(&depth)
            || rects.len() > abi::MAX_DEPTH_CLEARS - self.depth_clears.len()
        {
            return Err(INVALID);
        }
        let before_draw = u32::try_from(self.drawn.steps.len()).map_err(|_| INVALID)?;
        self.depth_clears
            .try_reserve(rects.len())
            .map_err(|_| OOM)?;
        self.depth_clears
            .extend(rects.iter().map(|&rect| abi::DepthClear {
                before_draw,
                rect,
                depth,
            }));
        self.used = true;
        Ok(())
    }

    pub(in crate::device) fn color_count(&self) -> usize {
        self.colors
    }

    pub(in crate::device) fn depth_format(&self) -> Option<vk::Format> {
        self.depth
    }

    /// Clear a part of one of the layers.
    pub(in crate::device) fn clear_layer(&mut self, layer: u32, clear: InlineClear) -> Result {
        if layer == 0 {
            return self.clear(clear);
        }
        if self.others.len() >= queue::MAX_OPS {
            return Err(OOM);
        }
        self.others.push((layer, clear));
        self.used = true;
        Ok(())
    }

    /// Clear a part of the targets that draws go to. A depth of 16 bits has an ABI of its
    /// own.
    fn clear(&mut self, clear: InlineClear) -> Result {
        let mut rest = clear;
        if self.depth == Some(vk::Format::D16_UNORM)
            && self.samples == Some(vk::SampleCountFlags::TYPE_1)
            && let Some(depth) = rest.depth.take()
        {
            self.clear_depth(&[clear.rect], depth)?;
        }
        match rest.color.is_some() || rest.depth.is_some() || rest.stencil.is_some() {
            true => self.clear_inline(rest),
            false => Ok(()),
        }
    }

    pub(in crate::device) fn clear_inline(&mut self, clear: InlineClear) -> Result {
        if let Some((idx, _)) = clear.color
            && idx as usize >= self.colors
        {
            return Err(UNSUPPORTED);
        }
        if clear.depth.is_some() || clear.stencil.is_some() {
            let fmt = self.depth.ok_or(UNSUPPORTED)?;
            if clear.stencil.is_some() && fmt != vk::Format::D24_UNORM_S8_UINT {
                return Err(UNSUPPORTED);
            }
        }
        if let Some(z) = clear.depth
            && !(0.0..=1.0).contains(&z)
        {
            return Err(INVALID);
        }
        if self.drawn.states.len() >= queue::MAX_OPS {
            return Err(OOM);
        }
        self.used = true;
        self.drawn.clear(clear);
        Ok(())
    }

    /// What is in the pass if that is only clears of the first color, for a
    /// draw that cannot be in this list.
    pub(in crate::device) fn color_clears(
        &self,
        samples: u32,
    ) -> Option<Vec<g31_abi::AttachmentClear>> {
        let clear = |entry: &Entry| match entry {
            Entry::Clear(InlineClear {
                rect,
                color: Some((0, color)),
                depth: None,
                stencil: None,
            }) => Some(g31_abi::AttachmentClear {
                rect: *rect,
                color: clear_bytes(*color),
                samples,
            }),
            _ => None,
        };
        let nothing_else = self.depth_clears.is_empty() && self.queries.is_empty();
        nothing_else
            .then(|| self.drawn.states.iter().map(clear).collect())
            .flatten()
    }

    /// Record a draw if the state is that of the last one, except for the push
    /// constants. False if it takes a closer look.
    pub(in crate::device) fn repeat(
        &mut self,
        state: &State,
        numbers: Numbers,
        indexed: bool,
    ) -> bool {
        let drawn = &mut self.drawn;
        let last = drawn.last.as_mut();
        let Some(last) = last.filter(|l| l.changes == state.changes && l.indexed == indexed) else {
            return false;
        };
        last.push(&mut drawn.push, &state.push);
        drawn.steps.push(numbers.of(last.step));
        true
    }
}

impl Last {
    /// Keep the push constants if they have changed.
    fn push(&mut self, all: &mut Vec<u8>, now: &Push) {
        if self.bytes != 0 && self.pushed != now.changes() {
            self.pushed = now.changes();
            self.step.push = all.len() as u32;
            all.extend_from_slice(now.bytes(self.bytes));
        }
    }
}

pub(in crate::device) struct ScopeData {
    pub(in crate::device) inside: Inside,
    pub inputs: Inputs,
    pub size: [u32; 2],
    pub layers: u32,
    /// The image that the samples of the color end in, if they need no memory.
    pub tile_resolve: Option<u64>,
    pub colors: Vec<Option<ColorTarget>>,
    pub depth: Option<DepthTarget>,
    pub required: bool,
}

impl ScopeData {
    /// A native load op covers the whole framebuffer. A partial pass must
    /// keep untouched pixels, even when the application discards the area, and
    /// clears it with the first commands.
    pub(in crate::device) fn partial_load(&mut self, area: [u32; 4]) -> Result {
        let taken = |op: &mut u32| std::mem::replace(op, abi::LOAD_OP_LOAD) == abi::LOAD_OP_CLEAR;
        let colors = self.colors.iter_mut().zip(0..);
        let colors = colors.filter_map(|(c, slot)| {
            let c = c.as_mut()?;
            taken(&mut c.load_op).then_some((slot, c.clear))
        });
        let colors: Vec<_> = colors.collect();
        let mut depth = None;
        let mut stencil = None;
        if let Some(d) = &mut self.depth {
            depth = taken(&mut d.load_op).then_some(d.clear_depth);
            stencil = taken(&mut d.stencil_load_op).then_some(d.clear_stencil);
        }
        let mut clears: Vec<_> = (colors.into_iter().map(Some))
            .map(|color| InlineClear {
                rect: area,
                color,
                depth: depth.take(),
                stencil: stencil.take(),
            })
            .collect();
        if depth.is_some() || stencil.is_some() {
            clears.push(InlineClear {
                rect: area,
                color: None,
                depth,
                stencil,
            });
        }
        for layer in 0..self.layers {
            for &clear in &clears {
                self.inside.clear_layer(layer, clear)?;
            }
        }
        self.inside.split();
        Ok(())
    }

    #[cfg(test)]
    pub(in crate::device) fn color_load(&self) -> u32 {
        self.colors[0].as_ref().unwrap().load_op
    }

    #[cfg(test)]
    pub(in crate::device) fn inline_clears(&self) -> Vec<InlineClear> {
        let clear = |entry: &Entry| match entry {
            Entry::Clear(clear) => Some(*clear),
            Entry::Draws(_) => None,
        };
        self.inside.drawn.states.iter().filter_map(clear).collect()
    }

    /// Whether the pass does anything. Without any command it may leave its images as they are.
    pub(in crate::device) fn should_emit(&self) -> bool {
        let loads = |op: u32| op == abi::LOAD_OP_LOAD;
        let keeps = (self.colors.iter().flatten()).all(|c| loads(c.load_op))
            && (self.depth.iter())
                .all(|d| loads(d.load_op) && d.stencil_load_op != abi::LOAD_OP_CLEAR);
        self.inside.used || self.required && !keeps
    }

    #[cfg(test)]
    pub(in crate::device) fn finish_one(self) -> RecordedPass {
        let mut passes = self.finish().unwrap();
        assert_eq!(passes.len(), 1);
        passes.remove(0)
    }

    /// A pass for each layer that has something to do.
    pub(in crate::device) fn finish(mut self) -> Result<Vec<RecordedPass>> {
        let others = std::mem::take(&mut self.inside.others);
        let clears = |op: u32| op == abi::LOAD_OP_CLEAR;
        let colors = self.colors.iter().flatten();
        let all = colors.map(|c| c.load_op).any(clears)
            || (self.depth.iter()).any(|d| clears(d.load_op) || clears(d.stencil_load_op));
        // The first draws find the color of a clear in what they read.
        if all && self.inside.slot.reads() {
            self.inside.drawn.splits.insert(0, Split::START);
        }
        let mut passes = Vec::new();
        for layer in 1..self.layers {
            let own = || others.iter().filter(|(of, _)| *of == layer);
            if !all && own().next().is_none() {
                continue;
            }
            let of = &self.inside;
            let mut inside = Inside::new(of.slot.clone(), of.samples, of.colors, of.depth);
            for &(_, clear) in own() {
                inside.clear(clear)?;
            }
            let color = |c: &ColorTarget| ColorTarget {
                target: c.target.at_layer(layer),
                ..*c
            };
            let depth = |d: &DepthTarget| DepthTarget {
                target: d.target.at_layer(layer),
                ..*d
            };
            let colors = self.colors.iter().map(|c| c.as_ref().map(color));
            passes.push(RecordedPass {
                inputs: Vec::new(),
                size: self.size,
                samples: inside.samples,
                tile_resolve: None,
                colors: colors.collect(),
                depth: self.depth.as_ref().map(depth),
                depth_clears: inside.depth_clears,
                drawn: Arc::new(inside.drawn),
                queries: Vec::new(),
            });
        }
        let inside = self.inside;
        passes.push(RecordedPass {
            inputs: self.inputs,
            size: self.size,
            samples: inside.samples,
            tile_resolve: self.tile_resolve,
            colors: self.colors,
            depth: self.depth,
            depth_clears: inside.depth_clears,
            drawn: Arc::new(inside.drawn),
            queries: inside.queries,
        });
        Ok(passes)
    }
}

pub(in crate::device::graphics) fn record_draw(
    p: &Arc<VkPipeline>,
    state: &State,
    place: rendering::Place<'_>,
    arguments: Arguments<Weak<memory::Backing>>,
    indexed: bool,
) -> Result {
    let (inside, area) = place.open()?;
    // Without any image the first pipeline says how many samples there are.
    if inside.slot != p.slot
        || *inside.samples.get_or_insert(p.samples) != p.samples
        || inside.colors != p.color_count
        || inside.depth.is_some() != p.has_depth
    {
        return Err(INVALID);
    }
    if p.discards {
        return Ok(());
    }
    let last = inside.drawn.last;
    // Often only the sets are other ones.
    let same = last.filter(|l| l.changes.state == state.changes.state && l.indexed == indexed);
    let number = match same {
        Some(last) => last.step.state,
        None => match capture(p, state, area, indexed)? {
            Some(captured) => inside.drawn.state(captured),
            None => return Ok(()),
        },
    };
    let pinfo = &p.program.info;
    let ubos = &pinfo.ubos[..pinfo.ubo_count as usize];
    let pushes = ubos.iter().any(|u| u.set == abi::PUSH_SET);
    let mut now = Last {
        changes: state.changes,
        indexed,
        pushed: 0,
        bytes: if pushes { Push::reach(&p.layout) } else { 0 },
        step: abi::Step {
            state: number,
            lists: inside.drawn.lists(p, number, &state.sets),
            ..abi::Step::default()
        },
    };
    match last.filter(|last| last.bytes == now.bytes) {
        Some(last) => (now.pushed, now.step.push) = (last.pushed, last.step.push),
        // Nothing has been kept for as many bytes.
        None => now.pushed = u64::MAX,
    }
    now.push(&mut inside.drawn.push, &state.push);
    inside.drawn.last = Some(now);
    inside.used = true;
    inside.drawn.draw(now.step, arguments);
    Ok(())
}

/// The state for a draw with this pipeline. None if nothing of it can be seen.
fn capture<'a>(
    p: &'a Arc<VkPipeline>,
    state: &'a State,
    area: [u32; 4],
    indexed: bool,
) -> Result<Option<Captured<'a>>> {
    let viewport = p.static_viewport.or(state.vk_viewport).ok_or(INVALID)?;
    // Keep the application viewport and therefore the interpolation domain.
    // Only the effective scissor limits rasterization to the active region.
    let rect = draw::intersection(p.static_scissor.or(state.scissor).ok_or(INVALID)?, area);
    if rect[2] == 0 || rect[3] == 0 {
        return Ok(None);
    }
    let scissor = rect.map(|v| v as i32);
    let index = if indexed {
        Some(state.index.as_ref().ok_or(INVALID)?)
    } else {
        None
    };
    let mut vbs = [None; abi::MAX_VERTEX_INPUTS];
    for bi in &p.bindings {
        let slot = bi.binding as usize;
        if slot < abi::MAX_VERTEX_INPUTS {
            vbs[slot] = state.inputs[slot].as_ref();
        }
    }
    if p.coverage.mask == 0 {
        // The attachment load and resolve still run for an empty pass.
        return Ok(None);
    }
    let depth_bias = match p.depth_bias {
        Bias::None => None,
        Bias::Fixed(factors) => Some(factors),
        Bias::Dynamic => Some(state.dyn_depth_bias.unwrap_or_default()),
    };
    // It is nothing for other primitives, which may leave any number there.
    let line_width = match p.topology {
        1 | 2 => p.line_width.or(state.dyn_line_width).unwrap_or(1.),
        _ => 1.,
    };
    let blend_constants = if p.dyn_blend_constants {
        state.dyn_blend_constants.unwrap_or(p.blend_constants)
    } else {
        p.blend_constants
    };
    let mut stencil = p.stencil;
    let mut stencil_back = p.stencil_back;
    if p.dyn_stencil_compare {
        if let Some(m) = state.dyn_stencil_compare_mask[0] {
            stencil.compare_mask = m;
        }
        if let Some(m) = state.dyn_stencil_compare_mask[1] {
            stencil_back.compare_mask = m;
        }
    }
    if p.dyn_stencil_write {
        if let Some(m) = state.dyn_stencil_write_mask[0] {
            stencil.write_mask = m;
        }
        if let Some(m) = state.dyn_stencil_write_mask[1] {
            stencil_back.write_mask = m;
        }
    }
    if p.dyn_stencil_reference {
        if let Some(r) = state.dyn_stencil_reference[0] {
            stencil.reference = r;
        }
        if let Some(r) = state.dyn_stencil_reference[1] {
            stencil_back.reference = r;
        }
    }
    Ok(Some(Captured {
        pipeline: p,
        vbs,
        index,
        viewport,
        scissor,
        depth_bias,
        line_width,
        blend_constants,
        stencil,
        stencil_back,
        query: state.query.as_ref().map(|Active { begun, .. }| begun),
    }))
}

pub(crate) struct RecordedPass {
    pub(super) inputs: Inputs,
    pub(super) size: [u32; 2],
    pub(super) samples: Option<vk::SampleCountFlags>,
    pub(super) tile_resolve: Option<u64>,
    pub(super) colors: Vec<Option<ColorTarget>>,
    pub(super) depth: Option<DepthTarget>,
    pub(super) depth_clears: Vec<abi::DepthClear>,
    /// A submission takes the numbers from here as well.
    pub(super) drawn: Arc<Drawn>,
    /// Those that end in this pass.
    pub(super) queries: Vec<Arc<Begun>>,
}
