//! The vectors between the stages: which varyings share one, and how much
//! memory it takes. Vertices store them for the fragment shader, and that is
//! most of what a vertex writes.
use super::*;
use g31_bifrost::triangle::{self, Numbers};

/// The lanes of one or more varyings.
#[derive(Clone, Debug)]
pub(super) struct PackedVarying {
    pub flat: bool,
    /// 16 bits are enough for all of them.
    coarse: bool,
    pub lanes: Vec<usize>,
}

impl PackedVarying {
    /// Those that nothing converts on the way.
    pub fn words(lanes: Vec<usize>) -> Self {
        Self {
            flat: true,
            coarse: false,
            lanes,
        }
    }
}

/// A varying that the fragment shader reads.
struct Passed {
    index: usize,
    flat: bool,
    coarse: bool,
    lanes: Vec<usize>,
}

pub(super) struct Packed {
    /// The vector and the first lane there of each varying that is in use.
    pub places: Vec<Option<(u8, u8)>>,
    pub vectors: Vec<PackedVarying>,
}

impl Packed {
    /// Give each varying of `fragment` the value from `vertex`. `used` has the
    /// number of lanes that matter. `whole` keeps all bits of all of them.
    pub fn new(
        vertex: &Shader<'_>,
        fragment: &Shader<'_>,
        used: &[u8],
        whole: bool,
    ) -> Result<Self> {
        let places_of_texels = places_of_texels(fragment);
        let mut passed = Vec::new();
        for (index, input) in fragment.general_varyings_in.iter().enumerate() {
            if used[index] == 0 {
                continue;
            }
            let decl = input.decl;
            let mut outputs = vertex.general_varyings_out.iter();
            let same = |v: &&Varying<'_>| match (v.location, input.location) {
                (Some(a), Some(b)) => a == b,
                _ => (v.decl.name, v.block, v.part) == (decl.name, input.block, input.part),
            };
            let Some(output) = outputs.find(same) else {
                return Err(error(decl.line, "fragment varying has no vertex producer"));
            };
            // In SPIR-V a vector can have components that the other stage does not read,
            // and only that one says how to interpolate.
            let fits = if fragment.translated {
                output.decl.width >= decl.width
            } else {
                let other = output.decl.interpolation;
                output.decl.width == decl.width
                    && decl.interpolation.matches(other, vertex.language)
            };
            if !fits || output.class != input.class {
                return Err(error(decl.line, "varying type or interpolation mismatch"));
            }
            let value = output
                .value
                .clone()
                .ok_or(error(decl.line, "vertex varying was never assigned"))?;
            let flat = decl.interpolation == Interpolation::Flat;
            passed.push(Passed {
                index,
                flat,
                coarse: input.coarse && !whole && !flat && !places_of_texels[index],
                lanes: value.idx[..value.len.min(usize::from(used[index]))].to_vec(),
            });
        }
        let declared: Vec<_> = passed.iter().collect();
        let mut longest = declared.clone();
        longest.sort_by_key(|new| std::cmp::Reverse(new.lanes.len()));
        // The fewest vectors, and else the first of these ways. Numbers with
        // fewer bits want vectors of their own, and pixels get the first ones
        // early, which are often what a shader starts with.
        let ways = [
            (&declared, true),
            (&declared, false),
            (&longest, true),
            (&longest, false),
        ];
        let packed = ways.map(|(order, apart)| Self::share(order, used.len(), apart));
        let packed = packed.into_iter().min_by_key(|p| p.vectors.len());
        let packed = packed.ok_or(error(1, "varyings"))?;
        if packed.vectors.len() > MAX_VARYINGS {
            let line = fragment.general_varyings_in[0].decl.line;
            return Err(error(line, "too many varyings"));
        }
        Ok(packed)
    }

    fn share(passed: &[&Passed], varyings: usize, apart: bool) -> Self {
        let mut packed = Self {
            places: vec![None; varyings],
            vectors: Vec::<PackedVarying>::new(),
        };
        for new in passed {
            let fits = |v: &PackedVarying| {
                v.flat == new.flat
                    && (!apart || v.coarse == new.coarse)
                    && v.lanes.len() + new.lanes.len() <= 4
            };
            let slot = packed.vectors.iter().position(fits);
            let slot = slot.unwrap_or_else(|| {
                packed.vectors.push(PackedVarying {
                    flat: new.flat,
                    coarse: true,
                    lanes: Vec::with_capacity(4),
                });
                packed.vectors.len() - 1
            });
            let vector = &mut packed.vectors[slot];
            packed.places[new.index] = Some((slot as u8, vector.lanes.len() as u8));
            vector.coarse &= new.coarse;
            vector.lanes.extend(&new.lanes);
        }
        packed
    }

    /// Where the vectors of a vertex lie, one behind the other.
    pub fn stored(&self) -> Vec<triangle::Varying> {
        let mut offset = 0;
        let place = |vector: &PackedVarying| {
            let stored = triangle::Varying {
                numbers: match (vector.flat, vector.coarse) {
                    (true, _) => Numbers::Words,
                    (_, true) => Numbers::Halves,
                    _ => Numbers::Floats,
                },
                lanes: vector.lanes.len() as u8,
                offset,
            };
            offset += stored.bytes() as u16;
            stored
        };
        self.vectors.iter().map(place).collect()
    }
}

/// The varyings that a position in a texture depends on. Textures have more
/// texels than 16 bits can tell apart.
fn places_of_texels(shader: &Shader<'_>) -> Vec<bool> {
    let mut found = vec![false; shader.general_varyings_in.len()];
    let mut seen = vec![false; shader.nodes.len()];
    let mut open = Vec::new();
    for lookup in &shader.lookups {
        lookup.for_each_source(|node| open.push(node));
    }
    while let Some(node) = open.pop() {
        if std::mem::replace(&mut seen[node], true) {
            continue;
        }
        let expr = shader.nodes[node];
        open.extend(expr.sources());
        let Expr::Input(_, slot) = expr else {
            continue;
        };
        if (GENERAL_VARYING_BASE..GENERAL_LOOKUP_BASE).contains(&slot) {
            let varying = usize::from(slot - GENERAL_VARYING_BASE) / 4;
            if let Some(found) = found.get_mut(varying) {
                *found = true;
            }
        } else if let Some(id) = shader.loop_of(expr) {
            // Any value of the loop may be the reason for this one.
            let l = &shader.general_loops[id];
            open.extend(l.init.iter().chain(&l.next).chain(&l.broken));
            open.push(l.cond);
        }
    }
    found
}
