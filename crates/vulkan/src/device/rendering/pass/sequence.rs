//! The subpasses of a render pass. Each becomes a job of its own, so an attachment is
//! loaded by the first one that uses it and keeps what it has from there on.
use super::*;

pub(in crate::device::rendering) struct Subpass {
    /// Slots can be empty. What a shader gives them is lost.
    pub(in crate::device::rendering) colors: Vec<Option<Attachment>>,
    /// Where the samples of each color go at the end, if anywhere.
    pub(super) resolves: Vec<Option<Attachment>>,
    pub(in crate::device::rendering) depth: Option<Attachment>,
    pub(super) inputs: Vec<Option<Attachment>>,
    pub(in crate::device::rendering) samples: Samples,
    pub(super) vk_fast: bool,
}

/// What has to be the same so that pipelines and framebuffers fit to another render pass.
/// None at the end of a list means no more than the end of it.
#[derive(PartialEq, Eq)]
pub(super) struct References {
    colors: Vec<Option<(F, Samples)>>,
    inputs: Vec<Option<(F, Samples)>>,
    depth: Option<(F, Samples)>,
}

fn kinds(attachments: &[Option<Attachment>]) -> Vec<Option<(F, Samples)>> {
    let used = attachments.iter().rposition(Option::is_some);
    let used = &attachments[..used.map_or(0, |last| last + 1)];
    used.iter()
        .map(|a| a.as_ref().map(Attachment::kind))
        .collect()
}

/// Own the compatibility key independently of the render-pass handle used at
/// pipeline creation. Vulkan allows that handle to be destroyed before a draw.
#[derive(Clone)]
pub(in crate::device) struct Slot {
    compatible: Arc<Compatibility>,
    index: usize,
}

impl PartialEq for Slot {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.compatible.fits(&other.compatible)
    }
}

impl Slot {
    /// Whether shaders can read the input attachment with this number.
    pub(in crate::device) fn accepts(&self, index: u32) -> bool {
        self.compatible.subpasses[self.index]
            .inputs
            .get(index as usize)
            .is_some_and(Option::is_some)
    }

    /// Whether shaders can read any input attachment.
    pub(in crate::device) fn reads(&self) -> bool {
        let inputs = &self.compatible.subpasses[self.index].inputs;
        inputs.iter().any(Option::is_some)
    }

    /// Whether there is more than a single pass with colors or depths.
    pub(in crate::device) fn split(&self) -> bool {
        self.compatible.subpasses.len() > 1
            || !self.compatible.subpasses[self.index].inputs.is_empty()
    }
}

/// The references of a subpass in the order of `vk::SubpassDescription`.
pub(super) struct Given<'a> {
    pub colors: &'a [vk::AttachmentReference],
    /// Empty, or as many as colors.
    pub resolves: &'a [vk::AttachmentReference],
    pub depth: Option<vk::AttachmentReference>,
    pub inputs: &'a [vk::AttachmentReference],
    pub preserve: &'a [u32],
}

impl Subpass {
    pub(super) fn new(
        logical: &Logical,
        descriptions: &[vk::AttachmentDescription],
        given: &Given<'_>,
    ) -> Result<Self> {
        let vk_fast = logical.vk_fast;
        let msaa = logical.msaa_support();
        let attachment = |role, reference: &vk::AttachmentReference| {
            if reference.attachment == vk::ATTACHMENT_UNUSED {
                return Ok(None);
            }
            Attachment::new(logical, role, descriptions, *reference).map(Some)
        };
        let all = |role, references: &[vk::AttachmentReference]| {
            let found = references.iter().map(|r| attachment(role, r));
            found.collect::<Result<Vec<_>>>()
        };
        let colors = all(U::COLOR_ATTACHMENT, given.colors)?;
        let resolves = all(U::COLOR_ATTACHMENT, given.resolves)?;
        let depth = match &given.depth {
            Some(reference) => attachment(U::DEPTH_STENCIL_ATTACHMENT, reference)?,
            None => None,
        };
        let inputs = all(U::INPUT_ATTACHMENT, given.inputs)?;
        // One image is no two outputs, but shaders can read what the pass draws to. A
        // barrier tells when they want to see it.
        let mut used = 0u64;
        for a in colors.iter().chain(&resolves).flatten().chain(&depth) {
            let bit = 1u64 << a.index;
            if used & bit != 0 {
                return Err(INVALID);
            }
            used |= bit;
        }
        let drawn = || colors.iter().flatten().chain(&depth);
        let samples = drawn().next().map_or(Samples::TYPE_1, Attachment::samples);
        if drawn().any(|a| a.samples() != samples) {
            return Err(UNSUPPORTED);
        }
        for (color, resolve) in colors.iter().zip(&resolves) {
            let Some(resolve) = resolve else {
                continue;
            };
            let color = color.as_ref().ok_or(INVALID)?;
            if samples != Samples::TYPE_4
                || resolve.samples() != Samples::TYPE_1
                || resolve.description.format != color.description.format
            {
                return Err(INVALID);
            }
        }
        let preserved = |&index: &u32| index != vk::ATTACHMENT_UNUSED;
        let known = |&index: &u32| (index as usize) < descriptions.len();
        if !given.preserve.iter().filter(|i| preserved(i)).all(known) {
            return Err(INVALID);
        }
        let four = samples == Samples::TYPE_4;
        // An older core takes a single color, with four samples or without.
        if !(vk_fast && (msaa || !four))
            && (!matches!(colors[..], [Some(_)]) || depth.is_some() || !inputs.is_empty())
        {
            return Err(UNSUPPORTED);
        }
        Ok(Self {
            colors,
            resolves,
            depth,
            inputs,
            samples,
            vk_fast: vk_fast && (!four || msaa),
        })
    }

    /// What draws in it have to know.
    pub(super) fn inside(&self, slot: Slot) -> Inside {
        let depth = self.depth.as_ref().map(|z| z.description.format);
        let nothing = self
            .colors
            .iter()
            .flatten()
            .chain(&self.depth)
            .next()
            .is_none();
        // Without any image the pipelines say how many samples there are.
        let samples = (!nothing).then_some(self.samples);
        Inside::new(slot, samples, self.colors.len(), depth)
    }

    /// The color that the older paths know of.
    pub(in crate::device::rendering) fn first(&self) -> Option<&Attachment> {
        self.colors.first().and_then(Option::as_ref)
    }

    pub(super) fn attachments(&self) -> impl Iterator<Item = &Attachment> {
        let drawn = self.colors.iter().chain(&self.resolves).flatten();
        drawn.chain(&self.depth).chain(self.inputs.iter().flatten())
    }

    fn attachments_mut(&mut self) -> impl Iterator<Item = &mut Attachment> {
        // An input that the subpass draws to as well comes after that.
        let drawn = self.colors.iter_mut().chain(&mut self.resolves);
        let read = self.inputs.iter_mut().flatten();
        drawn.flatten().chain(&mut self.depth).chain(read)
    }
}

impl Compatibility {
    pub(super) fn fits(&self, other: &Self) -> bool {
        std::ptr::eq(self, other) || self.subpasses == other.subpasses
    }
}

impl Pass {
    pub(in crate::device::rendering) fn slot(&self, index: usize) -> Result<Slot> {
        self.subpasses.get(index).ok_or(INVALID)?;
        Ok(Slot {
            compatible: self.compatible.clone(),
            index,
        })
    }

    pub(super) fn assemble(
        device: vk::Device,
        descriptions: &[vk::AttachmentDescription],
        mut subpasses: Vec<Subpass>,
    ) -> Result<Arc<Self>> {
        let mut used = [false; MAX_ATTACHMENTS];
        let mut references = Vec::with_capacity(subpasses.len());
        for s in &mut subpasses {
            references.push(References {
                colors: kinds(&s.colors),
                inputs: kinds(&s.inputs),
                depth: s.depth.as_ref().map(Attachment::kind),
            });
            for a in s.attachments_mut() {
                if std::mem::replace(&mut used[a.index], true) {
                    a.description.load_op = Load::LOAD;
                    a.description.stencil_load_op = Load::LOAD;
                } else if a.role == U::INPUT_ATTACHMENT && a.description.load_op == Load::CLEAR {
                    // An input-only first use cannot perform a load-op clear.
                    return Err(INVALID);
                }
            }
        }
        Ok(Arc::new(Self {
            device,
            subpasses,
            compatible: Arc::new(Compatibility {
                attachments: descriptions.iter().map(|a| (a.format, a.samples)).collect(),
                subpasses: references,
            }),
        }))
    }
}
