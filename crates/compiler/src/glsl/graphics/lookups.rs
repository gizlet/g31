//! Source-order texture accesses. The first result retains the four
//! legacy input slots, so unmodified one-sample programs stay on the
//! original emitter. Further results never alias uniform or system slots.
use super::*;

pub(super) const UV: u8 = 86;
pub(super) const ALL: u128 = 15 | (0xfff_u128 << 74);
const LIMIT: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ArrayLod {
    Implicit,
    Zero,
    Bias(usize),
    Explicit(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LookupKind {
    Sample2D,
    Volume { z: usize },
    Shadow { reference: usize },
    Bias { bias: usize },
    Lod { lod: usize },
    Grad { ddx: [usize; 2], ddy: [usize; 2] },
    Fetch { lod: usize, layer: Option<usize> },
    Array { layer: usize, lod: ArrayLod },
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Lookup {
    pub unit: u8,
    pub uv: [usize; 2],
    pub kind: LookupKind,
    pub first: usize,
    pub line: usize,
}
impl Lookup {
    pub fn for_each_source(self, mut f: impl FnMut(usize)) {
        f(self.uv[0]);
        f(self.uv[1]);
        match self.kind {
            LookupKind::Sample2D => {}
            LookupKind::Volume { z } => f(z),
            LookupKind::Shadow { reference } => f(reference),
            LookupKind::Bias { bias } => f(bias),
            LookupKind::Lod { lod } => f(lod),
            LookupKind::Fetch { lod, layer } => {
                f(lod);
                if let Some(layer) = layer {
                    f(layer);
                }
            }
            LookupKind::Grad { ddx, ddy } => {
                f(ddx[0]);
                f(ddx[1]);
                f(ddy[0]);
                f(ddy[1]);
            }
            LookupKind::Array { layer, lod } => {
                f(layer);
                match lod {
                    ArrayLod::Implicit | ArrayLod::Zero => {}
                    ArrayLod::Bias(v) | ArrayLod::Explicit(v) => f(v),
                }
            }
        }
    }
    pub fn map_sources(&mut self, mut f: impl FnMut(usize) -> usize) {
        self.uv[0] = f(self.uv[0]);
        self.uv[1] = f(self.uv[1]);
        match &mut self.kind {
            LookupKind::Sample2D => {}
            LookupKind::Volume { z } => *z = f(*z),
            LookupKind::Shadow { reference } => *reference = f(*reference),
            LookupKind::Bias { bias } => *bias = f(*bias),
            LookupKind::Lod { lod } => *lod = f(*lod),
            LookupKind::Fetch { lod, layer } => {
                *lod = f(*lod);
                if let Some(layer) = layer {
                    *layer = f(*layer);
                }
            }
            LookupKind::Grad { ddx, ddy } => {
                ddx[0] = f(ddx[0]);
                ddx[1] = f(ddx[1]);
                ddy[0] = f(ddy[0]);
                ddy[1] = f(ddy[1]);
            }
            LookupKind::Array { layer, lod } => {
                *layer = f(*layer);
                match lod {
                    ArrayLod::Implicit | ArrayLod::Zero => {}
                    ArrayLod::Bias(v) | ArrayLod::Explicit(v) => *v = f(*v),
                }
            }
        }
    }
    pub fn result(self, i: usize) -> Option<u8> {
        i.checked_sub(self.first)
            .filter(|n| *n < 4)
            .map(|n| n as u8)
    }
    fn plain(self, nodes: &[Expr]) -> bool {
        self.uv
            .iter()
            .enumerate()
            .all(|(k, &id)| nodes[id] == Expr::Input(Type::F32, UV + k as u8))
    }
}

impl Reader<'_> {
    pub(super) fn sample(&mut self, line: usize, modern: bool, depth: usize) -> Result<Value> {
        if self.buffer_sampler.is_some() {
            return Err(error(line, "samplerBuffer requires texelFetch"));
        }
        if self.language.modern() != modern && !(self.compat_fragment && !modern) {
            return Err(error(
                line,
                "texture function does not match the declared version",
            ));
        }
        self.p.expect("(")?;
        let name = self.language.identifier(&mut self.p)?;
        let unit = if Some(name) == self.sampler {
            0
        } else if Some(name) == self.second_sampler {
            1
        } else {
            return Err(error(line, "unknown sampler"));
        };
        self.p.expect(",")?;
        if self.language != Language::Desktop(110) && self.p.eat("gl_PointCoord") {
            if self.sampled || self.second_sampler.is_some() {
                return Err(error(line, "point lookups require a single sampler access"));
            }
            self.sample_point = true;
            self.p.expect(")")?;
            return self.texel(line);
        }
        if self.sample_point || self.lookups.len() >= LIMIT || self.input.is_none() {
            return Err(error(
                line,
                "unsupported texture coordinate or lookup count",
            ));
        }
        let prior = self.lookups.len();
        let coords = self.expr(0, depth + 1)?;
        self.p.expect(")")?;
        if prior != self.lookups.len()
            || self.sample_point
            || coords.class != Class::Float
            || coords.len != 2
            || coords.columns != 1
        {
            return Err(error(line, "expected independent vec2 coordinates"));
        }
        let base = if prior == 0 {
            0
        } else {
            74 + 4 * (prior as u8 - 1)
        };
        let first = self.p.nodes.len();
        let mut out = Value::floats(4, 1);
        for (lane, index) in out.idx.iter_mut().enumerate().take(4) {
            *index = self
                .p
                .push(Expr::Input(Type::F32, base + lane as u8), line)?;
        }
        self.lookups
            .try_reserve(1)
            .map_err(|_| error(line, "out of memory"))?;
        self.lookups.push(Lookup {
            unit,
            uv: [coords.idx[0], coords.idx[1]],
            kind: LookupKind::Sample2D,
            first,
            line,
        });
        self.sampled = true;
        Ok(out)
    }
}

impl Shader<'_> {
    pub(super) fn finish_lookups(&mut self, mask: u128, line: usize) -> Result<()> {
        if self.lookups.is_empty() {
            return Ok(());
        }
        let nodes = &self.nodes;
        self.lookups
            .retain(|t| matches!(nodes[t.first],Expr::Input(_,base) if mask&(15u128<<base)!=0));
        if self.lookups.is_empty() {
            return Err(error(line, "no live normalized lookup"));
        }
        if self.lookups.iter().all(|s| s.unit == 1) {
            self.sampler = self.second_sampler.take();
            for s in &mut self.lookups {
                s.unit = 0;
            }
        } else if self.lookups.iter().all(|s| s.unit == 0) {
            self.second_sampler = None;
        }
        let mut result = [false; MAX_NODES];
        // Validate the result graph separately. Coordinates may depend
        // on UV and numeric uniforms, never another texture result.
        for val in self.outputs.values().chain([self.main]) {
            for &i in &val.idx[..val.len] {
                result[i] = true
            }
        }
        for p in &self.discards {
            result[p.left] = true;
            result[p.right] = true;
        }
        let result_mask = dependencies(nodes, &mut result);
        if (result_mask >> UV) & 3 != 0 {
            return Err(error(line, "raw UV in sampled color is unsupported"));
        }
        if self.lookups.len() == 1
            && self.lookups[0].plain(nodes)
            && matches!(nodes[self.lookups[0].first], Expr::Input(_, 0))
        {
            self.lookups.clear();
            return Ok(());
        }
        let mut coord = [false; MAX_NODES];
        for sample in &self.lookups {
            for id in sample.uv {
                coord[id] = true;
            }
        }
        let allowed = ((1u128 << 60) - 16) | (3u128 << UV);
        if dependencies(nodes, &mut coord) & !allowed != 0
            || self.color_varying.is_some() && result_mask & (15u128 << COLOR_INPUT) != 0
            || !self.discards.is_empty()
            || result_mask & !(allowed | ALL) != 0
        {
            return Err(error(line, "unsupported dependent or mixed texture access"));
        }
        Ok(())
    }
}

pub(super) fn dependencies(nodes: &[Expr], live: &mut [bool]) -> u128 {
    let mut mask = 0;
    for (i, e) in nodes.iter().enumerate().rev() {
        if live[i] {
            if let Expr::Input(_, slot) = *e {
                mask |= 1u128 << slot
            }
            for s in e.sources() {
                live[s] = true;
            }
        }
    }
    mask
}
