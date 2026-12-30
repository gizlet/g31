use super::{
    Block, Declarations, Definition, Interface, Kind, Node, Result, Stage, Uniform, error,
};
use std::collections::BTreeMap;

impl Definition {
    fn check_match(&self, other: &Self) -> Result<()> {
        if self.instance.is_some() != other.instance.is_some()
            || self.dimensions != other.dimensions
            || self.packing != other.packing
            || self.record != other.record
            || self.binding != other.binding
        {
            return Err(error(other.line, "uniform blocks do not match"));
        }
        Ok(())
    }

    pub(super) fn resource_name(&self, mut element: u32) -> String {
        let mut name = self.name.clone();
        let mut stride = self.count;
        for dim in &self.dimensions {
            stride /= dim;
            name.push_str(&format!("[{}]", element / stride));
            element %= stride;
        }
        name
    }
}

impl Node {
    fn reflect(&self, out: &mut Vec<Uniform>, block: usize, name: &str, offset: u32) {
        match &self.kind {
            Kind::Record(_, fields) => {
                for f in fields {
                    let path = if name.is_empty() {
                        f.name.clone()
                    } else {
                        format!("{name}.{}", f.name)
                    };
                    f.node.reflect(out, block, &path, offset + f.offset);
                }
            }
            Kind::Array(child, count, stride) => {
                if matches!(child.kind, Kind::Value(..)) {
                    child.reflect(out, block, &format!("{name}[0]"), offset);
                    let last = out.last_mut().expect("value appends one uniform");
                    last.array_size = *count;
                    last.array_stride = *stride;
                } else {
                    for i in 0..*count {
                        child.reflect(out, block, &format!("{name}[{i}]"), offset + i * stride);
                    }
                }
            }
            Kind::Value(shape, row_major, _) => out.push(Uniform {
                name: name.to_owned(),
                block,
                shape: *shape,
                offset,
                array_size: 1,
                array_stride: 0,
                matrix_stride: if shape.columns > 1 { 16 } else { 0 },
                row_major: *row_major,
            }),
        }
    }
}

impl Interface {
    /// Merge declarations even when a stage did not read the member. Instance
    /// names may differ. Distinct blocks can share a binding point.
    pub fn link(vertex: &Declarations, fragment: &Declarations) -> Result<Self> {
        if vertex.stage != Stage::Vertex
            || fragment.stage != Stage::Fragment
            || vertex.language != fragment.language
        {
            return Err(error(1, "incompatible uniform block stages"));
        }
        let mut result = Self::default();
        let mut known = BTreeMap::<&str, (&Definition, usize)>::new();
        let mut bare = BTreeMap::new();
        let mut words = BTreeMap::new();
        for (stage, decls) in [vertex, fragment].into_iter().enumerate() {
            let mut blocks = Vec::new();
            if decls.apart {
                bare.clear();
            }
            for d in &decls.definitions {
                if let Some(&(first, start)) = known.get(d.name.as_str()) {
                    first.check_match(d)?;
                    for i in 0..d.count as usize {
                        let b = &mut result.blocks[start + i];
                        b.fragment = true;
                        blocks.push(start + i);
                    }
                    continue;
                }
                let start = result.blocks.len();
                known.insert(&d.name, (d, start));
                let prefix = if d.instance.is_some() {
                    d.name.as_str()
                } else {
                    for field in d.record.members() {
                        if bare.insert(&field.name, start).is_some()
                            || !fragment.apart && vertex.default_uniforms.contains(&field.name)
                            || decls.default_uniforms.contains(&field.name)
                            || !fragment.apart && fragment.default_uniforms.contains(&field.name)
                        {
                            return Err(error(
                                d.line,
                                "block member conflicts with a global uniform",
                            ));
                        }
                    }
                    ""
                };
                let base = result.uniforms.len();
                d.record.reflect(&mut result.uniforms, start, prefix, 0);
                for i in 0..d.count {
                    blocks.push(result.blocks.len());
                    result.blocks.push(Block {
                        name: d.resource_name(i),
                        size: d.record.bytes,
                        binding: d.binding.map_or(0, |b| b + i),
                        members: base..result.uniforms.len(),
                        vertex: stage == 0,
                        fragment: stage == 1,
                    });
                }
            }
            for w in &decls.words {
                let mut word = *w;
                word.block = blocks[word.block];
                let slot = words.entry((word.block, word.offset)).or_insert_with(|| {
                    let index = result.words.len();
                    result.words.push(word);
                    index
                });
                result.slots[stage].push(*slot);
            }
        }
        Ok(result)
    }

    /// Leave reflection entries intact, including the unused elements of
    /// arrays. Return a sparse old-local to new-linked map for the emitter.
    pub(in super::super) fn compact(
        &mut self,
        keep: impl Fn(Stage, usize) -> bool,
    ) -> [Vec<Option<usize>>; 2] {
        for block in &mut self.blocks {
            block.vertex = false;
            block.fragment = false;
        }
        let words = std::mem::take(&mut self.words);
        let mut indices = vec![None; words.len()];
        let mut remap = [Vec::new(), Vec::new()];
        for (i, stage) in [Stage::Vertex, Stage::Fragment].into_iter().enumerate() {
            let old = std::mem::take(&mut self.slots[i]);
            for (slot, word) in old.into_iter().enumerate() {
                let active = keep(stage, slot).then(|| {
                    let value = words[word];
                    let block = &mut self.blocks[value.block];
                    block.vertex |= stage == Stage::Vertex;
                    block.fragment |= stage == Stage::Fragment;
                    let index = *indices[word].get_or_insert_with(|| {
                        self.words.push(value);
                        self.words.len() - 1
                    });
                    self.slots[i].push(index);
                    index
                });
                remap[i].push(active);
            }
        }
        remap
    }

    /// Local scalar inputs in source order mapped to linked words. For a
    /// compiled Program only live inputs remain in each stage's list.
    pub fn slots(&self, stage: Stage) -> &[usize] {
        &self.slots[usize::from(stage == Stage::Fragment)]
    }

    /// Populate `self.words` with every 32-bit word of each live uniform block
    /// referenced by `Profile::General`, returning each linked block's starting
    /// word index within `self.words`.
    pub(in super::super) fn register_general_block_words(
        &mut self,
        block_active: &[(bool, bool)],
    ) -> Vec<Option<u16>> {
        let mut starts = vec![None; self.blocks.len()];
        self.words.clear();
        for (i, block) in self.blocks.iter_mut().enumerate() {
            let (v, f) = block_active.get(i).copied().unwrap_or((false, false));
            block.vertex = v;
            block.fragment = f;
            if v || f {
                let start = self.words.len();
                debug_assert!(start.is_multiple_of(4));
                starts[i] = Some(start as u16);
                let nwords = (block.size / 4) as usize;
                for w in 0..nwords {
                    self.words.push(super::Word {
                        block: i,
                        offset: (w as u32) * 4,
                        scalar: super::Scalar::Float,
                    });
                }
            }
        }
        starts
    }
}
