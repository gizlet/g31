//! Immutable scalar expressions. Vertex references are checked against
//! the actual input patch size when instantiating a shader.
use super::*;
use std::cell::RefCell;

#[derive(Clone, Copy, Debug)]
pub(super) enum Node {
    Math(Alu<usize>),
    Position { vertex: Option<u32>, lane: u8 },
    Invocation,
    Count,
    Patch,
    Coord(u8),
    Level(usize),
}
#[derive(Default)]
pub(super) struct Build(RefCell<Vec<Node>>);
impl Ops<usize> for Build {
    fn op(&self, op: Alu<usize>) -> usize {
        // Fold pure f32 constant subexpressions once. The stored constant
        // drives both shader lowering and launch-size bounds.
        let value = (|| {
            let nodes = self.0.borrow();
            let literal = |i: usize| match nodes[i] {
                Node::Math(Alu::Literal(v)) => Some(v),
                _ => None,
            };
            Some(match op {
                Alu::Add(x, y) => literal(x)? + literal(y)?,
                Alu::Sub(x, y) => literal(x)? - literal(y)?,
                Alu::Mul(x, y) => literal(x)? * literal(y)?,
                Alu::Rcp(x) => literal(x)?.recip(),
                Alu::Min(x, y) => literal(x)?.min(literal(y)?),
                Alu::Max(x, y) => literal(x)?.max(literal(y)?),
                Alu::Remainder(x, y) => literal(x)? % literal(y)?,
                Alu::Eq(x, y, a, d) => literal(if literal(x)? == literal(y)? { a } else { d })?,
                Alu::Gt(x, y, a, d) => literal(if literal(x)? > literal(y)? { a } else { d })?,
                Alu::Ge(x, y, a, d) => literal(if literal(x)? >= literal(y)? { a } else { d })?,
                Alu::Literal(_) => return None,
            })
        })();
        self.push(Node::Math(
            value.filter(|v| v.is_finite()).map_or(op, Alu::Literal),
        ))
    }
}
impl Build {
    pub fn push(&self, node: Node) -> usize {
        let mut expr = self.0.borrow_mut();
        let n = expr.len();
        expr.push(node);
        n
    }
    pub fn invocation(&self, i: usize) -> bool {
        matches!(self.0.borrow().get(i), Some(Node::Invocation))
    }
    pub fn finish(self) -> Box<[Node]> {
        self.0.into_inner().into_boxed_slice()
    }
}

#[derive(Debug)]
pub(super) struct Graph {
    pub nodes: Box<[Node]>,
    pub position: [usize; 4],
    pub varying: Option<[usize; 4]>,
    pub size: Option<usize>,
    pub levels: [Option<usize>; 6],
}

impl Graph {
    /// An unbounded input never decreases the advertised maximum. Only
    /// literals and proven non-increasing caps contribute smaller bounds.
    pub fn level_limit(&self) -> u32 {
        let mut high = Vec::<f32>::with_capacity(self.nodes.len());
        for &n in &self.nodes {
            let bound = match n {
                Node::Math(Alu::Literal(v)) => v,
                Node::Math(Alu::Min(a, d)) => high[a].min(high[d]),
                Node::Math(Alu::Max(a, d)) => high[a].max(high[d]),
                Node::Math(Alu::Add(a, d)) => high[a] + high[d],
                Node::Math(Alu::Eq(_, _, a, d) | Alu::Gt(_, _, a, d) | Alu::Ge(_, _, a, d)) => {
                    high[a].max(high[d])
                }
                _ => f32::INFINITY,
            };
            high.push(bound);
        }
        self.levels
            .iter()
            .flatten()
            .map(|&i| high[i].ceil().clamp(1., 64.) as u32)
            .max()
            .unwrap_or(1)
    }

    pub fn instantiate(
        &self,
        b: &Builder,
        vertices: u32,
        patch: V,
        coords: Option<[V; 3]>,
        lanes: u32,
    ) -> Result<Vec<V>> {
        if !(1..=32).contains(&vertices) {
            return Err(error(1, "invalid input patch size"));
        }
        let mut values = Vec::<V>::new();
        values
            .try_reserve_exact(self.nodes.len())
            .map_err(|_| error(1, "tessellation expression allocation failed"))?;
        let step = if coords.is_some() { 48 } else { 16 };
        let position = |i: u32, lane: u8| b.load4(i * step)[lane as usize];
        for &node in &self.nodes {
            let v = match node {
                Node::Math(op) => op.lower(b, |i| values[i]),
                Node::Coord(i) => {
                    coords.ok_or(error(1, "coordinate outside evaluation stage"))?[i as usize]
                }
                Node::Count => b.literal(vertices as f32),
                Node::Patch => patch,
                Node::Level(i) => b.load(16 + 4 * i as u32),
                Node::Invocation => b.local_x(),
                Node::Position {
                    vertex: Some(i),
                    lane,
                } if i < vertices => position(i, lane),
                Node::Position { vertex: None, lane } if lanes > 0 && lanes <= vertices => {
                    let mut selected = position(0, lane);
                    for i in 1..lanes {
                        selected = b.eq(
                            b.local_x(),
                            b.literal(i as f32),
                            position(i, lane),
                            selected,
                        );
                    }
                    selected
                }
                Node::Position { .. } => {
                    return Err(error(1, "gl_in index exceeds input patch size"));
                }
            };
            values.push(v);
        }
        Ok(values)
    }
}
