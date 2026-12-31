//! Outer bounds for triangles whose clip XY has a common homogeneous factor.
//! Analyze the same optimized SSA as the VS. Only intervals of input lanes are
//! needed at draw time, regardless of the number of triangles or their indices.
use super::{AffineTerm, Expr, Shader, Type};
use g31_bifrost::isa::Bitwise;

const MAX_NODES: usize = 24;

#[derive(Clone, Copy, Debug)]
enum Source {
    Lane(u8),
    Const(f32),
    Uniform(u16),
}

#[derive(Clone, Copy, Debug)]
enum Step {
    Read(Source),
    Add(u8, u8),
    Sub(u8, u8),
    Mul(u8, u8),
    Fma(u8, u8, u8, bool),
}

#[derive(Clone, Copy, Debug)]
enum Word {
    Add(u32),
    Sub(u32),
    And(u32),
}

#[derive(Debug)]
pub struct TilePosition {
    pub attr: u8,
    w: Source,
    words: Box<[Word]>,
    steps: Box<[Step]>,
    xy: [u8; 2],
}

pub(super) fn detect(
    vertex: &Shader<'_>,
    term_of: &impl Fn(usize) -> Option<AffineTerm>,
    attr_of: &impl Fn(usize) -> Option<(u8, u8)>,
) -> Option<TilePosition> {
    let nodes = &vertex.nodes;
    if vertex.main.len != 4 {
        return None;
    }
    let [x, y, _, w, ..] = vertex.main.idx[..] else {
        return None;
    };
    let factor = |id| match nodes[id] {
        Expr::FMul(a, b) if a == w => Some(b),
        Expr::FMul(a, b) if b == w => Some(a),
        _ if nodes[w] == Expr::Literal(Type::F32, 1f32.to_bits()) => Some(id),
        _ => None,
    };
    let (x, y) = (factor(x)?, factor(y)?);
    let mut attr = None;
    let mut source = |id| {
        if !matches!(
            nodes[id],
            Expr::Input(Type::F32, _)
                | Expr::Literal(Type::F32, _)
                | Expr::UniformLoad {
                    dynamic_index: None,
                    ..
                }
        ) {
            return None;
        }
        if let Some((slot, lane)) = attr_of(id) {
            if *attr.get_or_insert(slot) != slot {
                return None;
            }
            return Some(Source::Lane(lane));
        }
        match term_of(id)? {
            AffineTerm::Const(c) => Some(Source::Const(c)),
            AffineTerm::Uniform(n) => Some(Source::Uniform(n)),
            AffineTerm::ScaleBias(..) => None,
        }
    };
    // Bitcasts preserve the SSA word. Only exact, bounded integer operations
    // on a single source word are allowed between the two bitcasts.
    let mut words = Vec::new();
    let mut id = w;
    let w = loop {
        if let Some(s) = source(id) {
            break s;
        }
        if words.len() >= 4 {
            return None;
        }
        let (a, b, op): (_, _, fn(u32) -> Word) = match nodes[id] {
            Expr::IAdd(a, b) => (a, b, Word::Add),
            Expr::ISub(a, b) => (a, b, Word::Sub),
            Expr::Bitwise(Bitwise::And, a, b) => (a, b, Word::And),
            _ => return None,
        };
        let (child, bits) = match (nodes[a], nodes[b]) {
            (_, Expr::Literal(_, k)) => (a, k),
            (Expr::Literal(_, k), _) if !matches!(nodes[id], Expr::ISub(..)) => (b, k),
            _ => return None,
        };
        words.push(op(bits));
        id = child;
    };
    words.reverse();

    fn collect(
        nodes: &[Expr],
        id: usize,
        depth: usize,
        source: &mut impl FnMut(usize) -> Option<Source>,
        steps: &mut Vec<(usize, Step)>,
    ) -> Option<u8> {
        if depth >= MAX_NODES || steps.len() >= MAX_NODES {
            return None;
        }
        if let Some(pos) = steps.iter().position(|&(i, _)| i == id) {
            return Some(pos as u8);
        }
        let mut sub = |child| collect(nodes, child, depth + 1, source, steps);
        let step = match nodes[id] {
            Expr::FAdd(a, b) => Step::Add(sub(a)?, sub(b)?),
            Expr::FSub(a, b) => Step::Sub(sub(a)?, sub(b)?),
            Expr::FMul(a, b) => Step::Mul(sub(a)?, sub(b)?),
            Expr::Fma(a, b, c) => Step::Fma(sub(a)?, sub(b)?, sub(c)?, false),
            Expr::FNma(a, b, c) => Step::Fma(sub(a)?, sub(b)?, sub(c)?, true),
            _ => Step::Read(source(id)?),
        };
        let pos = steps.len();
        if pos >= MAX_NODES {
            return None;
        }
        steps.push((id, step));
        Some(pos as u8)
    }
    let mut steps = Vec::new();
    let xy = [
        collect(nodes, x, 0, &mut source, &mut steps)?,
        collect(nodes, y, 0, &mut source, &mut steps)?,
    ];
    Some(TilePosition {
        attr: attr?,
        w,
        words: words.into_boxed_slice(),
        steps: steps.into_iter().map(|(_, step)| step).collect(),
        xy,
    })
}

#[derive(Clone, Copy, Default)]
struct Span(f64, f64);

// Classify before doing any host floating point operations, including on
// signaling NaNs. The exponent cap also bounds every intermediate product.
fn valid(x: f32) -> bool {
    let mag = x.to_bits() & 0x7fff_ffff;
    mag == 0 || (f32::MIN_POSITIVE.to_bits()..=((1u64 << 40) as f32).to_bits()).contains(&mag)
}

impl Span {
    fn rounded(self) -> Option<Self> {
        let mag = self.0.abs().max(self.1.abs());
        if mag > (1u64 << 40) as f64 {
            return None;
        }
        // Evaluate endpoints in binary64, round out by several FP32 ulps,
        // including flush to zero. Widening the product before a fused add
        // covers both fused and separately rounded multiply-adds.
        let pad = mag * (4. * f64::from(f32::EPSILON)) + 2. * f64::from(f32::MIN_POSITIVE);
        Some(Self(self.0 - pad, self.1 + pad))
    }
    fn add(self, rhs: Self) -> Option<Self> {
        Self(self.0 + rhs.0, self.1 + rhs.1).rounded()
    }
    fn neg(self) -> Self {
        Self(-self.1, -self.0)
    }
    fn mul(self, rhs: Self) -> Option<Self> {
        let a = self.0 * rhs.0;
        let b = self.0 * rhs.1;
        let c = self.1 * rhs.0;
        let d = self.1 * rhs.1;
        Self(a.min(b).min(c).min(d), a.max(b).max(c).max(d)).rounded()
    }
}

impl TilePosition {
    /// Input must cover every referenced vertex of `attr`. The result is
    /// [min_x, min_y, max_x, max_y] in NDC. No coverage or Z test is implied.
    pub fn ndc_bounds(
        &self,
        values: &[f32],
        vertices: impl Iterator<Item = [f32; 4]>,
    ) -> Option<[f64; 4]> {
        let mut low = [f32::MAX; 4];
        let mut high = [f32::MIN; 4];
        for (i, v) in vertices.enumerate() {
            if i >= 384 || !v.into_iter().all(valid) {
                return None;
            }
            for lane in 0..4 {
                low[lane] = low[lane].min(v[lane]);
                high[lane] = high[lane].max(v[lane]);
            }
        }
        if low[0] > high[0] {
            return None;
        }
        let read = |s| {
            let value = match s {
                Source::Lane(lane) => return Some((low[lane as usize], high[lane as usize])),
                Source::Const(c) => c,
                Source::Uniform(n) => *values.get(usize::from(n))?,
            };
            valid(value).then_some((value, value))
        };
        let (w0, w1) = read(self.w)?;
        if w0 <= 0. {
            return None;
        }
        // Positive floats have monotonically increasing unsigned words.
        // Clearing bits can decrease a word by at most the complement mask.
        let (mut lo, mut hi) = (w0.to_bits(), w1.to_bits());
        for &op in &self.words {
            (lo, hi) = match op {
                Word::Add(k) => (lo.checked_add(k)?, hi.checked_add(k)?),
                Word::Sub(k) => (lo.checked_sub(k)?, hi.checked_sub(k)?),
                Word::And(k) => (lo.saturating_sub(!k), hi),
            };
        }
        // The VS clamps the reciprocal at 32768. Keep a factor of two
        // headroom there, and keep both W and its inverse normal and bounded.
        if lo < (1f32 / 16384.).to_bits() || hi > ((1u32 << 30) as f32).to_bits() {
            return None;
        }
        let mut result = [Span::default(); MAX_NODES];
        for (i, &op) in self.steps.iter().enumerate() {
            let get = |index: u8| result[usize::from(index)];
            result[i] = match op {
                Step::Read(s) => {
                    let (lo, hi) = read(s)?;
                    Span(f64::from(lo), f64::from(hi))
                }
                Step::Add(a, b) => get(a).add(get(b))?,
                Step::Sub(a, b) => get(a).add(get(b).neg())?,
                Step::Mul(a, b) => get(a).mul(get(b))?,
                Step::Fma(a, b, c, neg) => {
                    let product = get(a).mul(get(b))?;
                    get(c).add(if neg { product.neg() } else { product })?
                }
            };
        }
        // Positive W keeps projected triangle edges inside the projected
        // vertex hull, even after clipping in Z. The common factor and its
        // reciprocal are evaluated in FP32. Budget 2^-12 relative error for
        // both multiplies and FRCP, plus possible FTZ before projection.
        let [x, y] = self.xy.map(|i| result[usize::from(i)]);
        let pad =
            |s: Span| s.0.abs().max(s.1.abs()) / 4096. + 32768. * f64::from(f32::MIN_POSITIVE);
        Some([x.0 - pad(x), y.0 - pad(y), x.1 + pad(x), y.1 + pad(y)])
    }
}
