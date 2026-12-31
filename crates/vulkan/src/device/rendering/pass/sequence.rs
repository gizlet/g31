//! Split inline render passes on subpass boundaries. An attachment is loaded
//! once, stored between jobs, then transitioned to its final layout once.
use super::*;

pub(in crate::device::rendering) struct Subpass {
    pub(in crate::device::rendering) colors: Vec<Attachment>,
    pub(super) resolve: Option<Attachment>,
    pub(in crate::device::rendering) depth: Option<Attachment>,
    pub(super) inputs: Vec<Option<Attachment>>,
    preserve: Vec<u32>,
    pub(super) vk_fast: bool,
}

#[derive(PartialEq, Eq)]
pub(super) struct References {
    colors: Vec<usize>,
    inputs: Vec<Option<usize>>,
    resolve: Option<usize>,
    depth: Option<usize>,
    preserve: Vec<u32>,
}

/// Own the compatibility key independently of the render-pass handle used at
/// pipeline creation. Vulkan allows that handle to be destroyed before a draw.
#[derive(PartialEq, Eq)]
pub(in crate::device) struct Slot {
    compatible: Arc<Compatibility>,
    index: usize,
}

impl Slot {
    pub(in crate::device) fn accepts(&self, index: u32) -> bool {
        self.compatible.subpasses[self.index]
            .inputs
            .get(index as usize)
            .is_some_and(Option::is_some)
    }

    pub(in crate::device) fn split(&self) -> bool {
        self.compatible.subpasses.len() > 1
            || !self.compatible.subpasses[self.index].inputs.is_empty()
    }

    /// Native fragment jobs already wait on the last read/write fence for each
    /// directly bound render target, including input reads. Stronger stage
    /// scopes and dependencies without a shared BO require queue-wide ordering.
    pub(in crate::device) fn waits(&self, read_mask: u32) -> (bool, bool) {
        let dst = &self.compatible.subpasses[self.index];
        // A depth-only producer may be surrounded by external shader reads.
        // Honor their declared ordering even when there is only one subpass.
        if !self.split() && !dst.colors.is_empty() {
            return (false, false);
        }
        let stages = vk::PipelineStageFlags::FRAGMENT_SHADER
            | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
            | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
        let here = self.index as u32;
        let mut before = false;
        let mut after = false;
        for &[src, dest, _, dst_stages, ..] in &self.compatible.dependencies {
            if src == here && dest == vk::SUBPASS_EXTERNAL {
                after = true;
            }
            if dest != here {
                continue;
            }
            if src == vk::SUBPASS_EXTERNAL
                || !stages.contains(vk::PipelineStageFlags::from_raw(dst_stages))
            {
                before = true;
                continue;
            }
            let src = &self.compatible.subpasses[src as usize];
            let shared = src.colors.iter().any(|color| {
                dst.colors.contains(color)
                    || dst
                        .inputs
                        .iter()
                        .enumerate()
                        .any(|(i, input)| read_mask & (1 << i) != 0 && *input == Some(*color))
            });
            before |= !shared;
        }
        (before, after)
    }
}

impl Subpass {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        logical: &Logical,
        descriptions: &[vk::AttachmentDescription],
        color_refs: &[vk::AttachmentReference],
        resolves: &[vk::AttachmentReference],
        depth_ref: Option<vk::AttachmentReference>,
        input_refs: &[vk::AttachmentReference],
        preserve: &[u32],
    ) -> Result<Self> {
        let vk_fast = logical.vk_fast;
        let msaa = logical.msaa_support();
        let mut used = 0u32;
        let mut output = |role, r| {
            let att = Attachment::new(logical, role, descriptions, r)?;
            let bit = 1u32 << att.index;
            if used & bit != 0 {
                return Err(INVALID);
            }
            used |= bit;
            Ok(att)
        };
        let colors = color_refs
            .iter()
            .map(|&r| output(U::COLOR_ATTACHMENT, r))
            .collect::<Result<Vec<_>>>()?;
        let depth = depth_ref
            .filter(|r| r.attachment != vk::ATTACHMENT_UNUSED)
            .map(|r| {
                if !vk_fast {
                    return Err(UNSUPPORTED);
                }
                output(U::DEPTH_STENCIL_ATTACHMENT, r)
            })
            .transpose()?;
        let primary = colors.first().or(depth.as_ref()).ok_or(UNSUPPORTED)?;
        if colors
            .iter()
            .chain(&depth)
            .any(|a| a.description.samples != primary.description.samples)
            || (colors.len() > 1 && primary.description.samples != Samples::TYPE_1)
        {
            return Err(UNSUPPORTED);
        }
        let four = primary.description.samples == Samples::TYPE_4;
        if four && (colors.is_empty() || (depth.is_some() && !msaa)) {
            return Err(UNSUPPORTED);
        }
        if colors.is_empty() {
            // D24S8 restore reloads both aspects together. Mixing LOAD and
            // CLEAR would expose the wrong data on the cleared aspect.
            let a = primary.description;
            if matches!(
                (a.load_op, a.stencil_load_op),
                (Load::LOAD, Load::CLEAR) | (Load::CLEAR, Load::LOAD)
            ) {
                return Err(UNSUPPORTED);
            }
        }
        if resolves
            .iter()
            .skip(1)
            .any(|r| r.attachment != vk::ATTACHMENT_UNUSED)
        {
            return Err(UNSUPPORTED);
        }
        let resolve = resolves
            .first()
            .copied()
            .filter(|r| r.attachment != vk::ATTACHMENT_UNUSED)
            .map(|r| output(U::COLOR_ATTACHMENT, r))
            .transpose()?;
        if let Some(r) = &resolve
            && (colors.len() != 1
                || !four
                || r.description.samples != Samples::TYPE_1
                || primary.description.format != r.description.format)
        {
            return Err(INVALID);
        }
        let mut inputs = Vec::with_capacity(input_refs.len());
        for &r in input_refs {
            if r.attachment == vk::ATTACHMENT_UNUSED {
                inputs.push(None);
                continue;
            }
            let att = Attachment::new(logical, U::INPUT_ATTACHMENT, descriptions, r)?;
            let bit = 1u32 << att.index;
            // The split-job path needs a stable read-only source. A feedback
            // loop within one subpass would require a different implementation.
            if used & bit != 0 {
                return Err(UNSUPPORTED);
            }
            used |= bit;
            inputs.push(Some(att));
        }
        for &index in preserve {
            if index as usize >= descriptions.len() || used & (1 << index) != 0 {
                return Err(INVALID);
            }
            used |= 1 << index;
        }
        Ok(Self {
            colors,
            resolve,
            depth,
            inputs,
            preserve: preserve.to_vec(),
            vk_fast: vk_fast && (!four || msaa),
        })
    }

    /// What draws in it have to know.
    pub(super) fn inside(&self, slot: Slot) -> Result<Inside> {
        let samples = self.primary()?.description.samples;
        let depth = self.depth.as_ref().map(|z| z.description.format);
        Ok(Inside::new(slot, samples, self.colors.len(), depth))
    }

    /// Resolve after load/store transitions have been assigned during assembly.
    pub(in crate::device::rendering) fn primary(&self) -> Result<&Attachment> {
        self.colors
            .first()
            .or(self.depth.as_ref())
            .ok_or(UNSUPPORTED)
    }

    pub(super) fn attachments(&self) -> impl Iterator<Item = &Attachment> {
        self.colors
            .iter()
            .chain(&self.resolve)
            .chain(&self.depth)
            .chain(self.inputs.iter().flatten())
    }

    fn attachments_mut(&mut self) -> impl Iterator<Item = &mut Attachment> {
        self.colors
            .iter_mut()
            .chain(&mut self.resolve)
            .chain(&mut self.depth)
            .chain(self.inputs.iter_mut().flatten())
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
        dependencies: Vec<[u32; 7]>,
    ) -> Result<Arc<Self>> {
        let split = subpasses.len() > 1 || subpasses.iter().any(|s| !s.inputs.is_empty());
        let mut previous = [None; MAX_ATTACHMENTS];
        let mut refs = Vec::with_capacity(subpasses.len());
        for s in &mut subpasses {
            if split
                && (!s.vk_fast
                    || s.primary()?.description.samples != Samples::TYPE_1
                    || s.resolve.is_some())
            {
                return Err(UNSUPPORTED);
            }
            refs.push(References {
                colors: s.colors.iter().map(|a| a.index).collect(),
                inputs: s.inputs.iter().map(|a| a.map(|i| i.index)).collect(),
                resolve: s.resolve.map(|a| a.index),
                depth: s.depth.map(|a| a.index),
                preserve: std::mem::take(&mut s.preserve),
            });
            for a in s.attachments_mut() {
                if let Some(layout) = previous[a.index].replace(a.active) {
                    a.description.initial_layout = layout;
                    a.description.load_op = Load::LOAD;
                    if a.role == U::DEPTH_STENCIL_ATTACHMENT
                        && a.description.format == F::D24_UNORM_S8_UINT
                    {
                        a.description.stencil_load_op = Load::LOAD;
                    }
                } else if a.role == U::INPUT_ATTACHMENT && a.description.load_op == Load::CLEAR {
                    // An input-only first use cannot perform a load-op clear.
                    return Err(INVALID);
                }
            }
        }
        if previous[..descriptions.len()].contains(&None) {
            return Err(UNSUPPORTED);
        }
        let mut seen = [false; MAX_ATTACHMENTS];
        for s in subpasses.iter_mut().rev() {
            for a in s.attachments_mut() {
                if std::mem::replace(&mut seen[a.index], true) {
                    a.description.final_layout = a.active;
                }
            }
        }
        Ok(Arc::new(Self {
            device,
            subpasses,
            compatible: Arc::new(Compatibility {
                attachments: descriptions.iter().map(|a| (a.format, a.samples)).collect(),
                subpasses: refs,
                dependencies,
            }),
        }))
    }
}
