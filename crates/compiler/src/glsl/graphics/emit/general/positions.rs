//! Where the vertices of a small draw go. A pass that keeps what its images have needs only
//! the tiles that something is drawn in, and for a few vertices the CPU finds these at once.
use super::super::super::Shader;
use crate::Expr;
use std::collections::HashMap;

/// Shaders with more operations than this for a position take too long.
const MOST: usize = 96;
/// The GPU multiplies with `1 / w`, which it limits to the inverse of this.
const NEAREST: f32 = 1. / 32768.;

/// Where a word comes from that the shader does not compute.
#[derive(Clone, Copy, Debug)]
pub(super) enum Outside {
    Attribute {
        slot: u8,
        lane: u8,
    },
    Uniform(u16),
    /// A word of an element, whose number is that of a node. The first one stands for all
    /// that are not there.
    Element {
        first: u16,
        stride: u8,
        count: u16,
        index: usize,
    },
}

#[derive(Clone, Copy, Debug)]
enum Step {
    /// The operands are steps, or the index of an element is one.
    Of(Expr),
    From(Outside),
}

/// The part of a vertex shader that computes `gl_Position`.
#[derive(Debug)]
pub struct Positions {
    steps: Box<[Step]>,
    /// Those that have x, y and w.
    results: [usize; 3],
}

pub(super) fn find(
    vertex: &Shader<'_>,
    outside: &impl Fn(usize) -> Option<Outside>,
) -> Option<Positions> {
    if vertex.main.len != 4 {
        return None;
    }
    let mut steps = Vec::new();
    // The step of each node, or a mark that it waits for its operands.
    let mut places: HashMap<usize, Option<usize>> = HashMap::new();
    let mut add = |root: usize| {
        let mut open = vec![root];
        while let Some(&id) = open.last() {
            if let Some(Some(_)) = places.get(&id) {
                open.pop();
                continue;
            }
            let expr = vertex.nodes[id];
            let from = match expr {
                Expr::Input(..) | Expr::UniformLoad { .. } => Some(outside(id)?),
                _ => None,
            };
            let operands: Vec<usize> = match from {
                Some(Outside::Element { index, .. }) => vec![index],
                Some(_) => Vec::new(),
                None => expr.sources().collect(),
            };
            let before = open.len();
            open.extend(
                operands
                    .iter()
                    .filter(|n| !matches!(places.get(n), Some(Some(_)))),
            );
            if open.len() > before {
                // An operand that waits itself would need its own result.
                if places.insert(id, None).is_some() {
                    return None;
                }
                continue;
            }
            if steps.len() == MOST {
                return None;
            }
            let step_of = |node: usize| places[&node].expect("the operands come first");
            steps.push(match from {
                Some(Outside::Element {
                    first,
                    stride,
                    count,
                    index,
                }) => Step::From(Outside::Element {
                    first,
                    stride,
                    count,
                    index: step_of(index),
                }),
                Some(from) => Step::From(from),
                None => Step::Of(renamed(expr, step_of)),
            });
            places.insert(id, Some(steps.len() - 1));
            open.pop();
        }
        places[&root]
    };
    let [x, y, _, w, ..] = vertex.main.idx[..] else {
        return None;
    };
    let results = [add(x)?, add(y)?, add(w)?];
    Some(Positions {
        steps: steps.into_boxed_slice(),
        results,
    })
}

/// The same operation on other operands.
fn renamed(expr: Expr, of: impl Fn(usize) -> usize) -> Expr {
    let last = expr.sources().max().map_or(0, |last| last + 1);
    let mut map = vec![0; last];
    for operand in expr.sources() {
        map[operand] = of(operand);
    }
    expr.remap(&map)
}

impl Positions {
    /// The numbers of the attributes that it reads, some of them several times.
    pub fn attributes(&self) -> impl Iterator<Item = u8> + '_ {
        self.steps.iter().filter_map(|step| match step {
            Step::From(Outside::Attribute { slot, .. }) => Some(*slot),
            _ => None,
        })
    }

    /// The corners `[x, y, x, y]` of the rectangle around so many vertices, in normalized
    /// coordinates. It has rounding errors. None if a vertex is not in front of the eye.
    pub fn bounds(
        &self,
        uniforms: &[f32],
        vertices: usize,
        attribute: impl Fn(u8, usize) -> [f32; 4],
    ) -> Option<[f32; 4]> {
        let mut words = [0; MOST];
        let mut found = [f32::INFINITY, f32::INFINITY, -f32::INFINITY, -f32::INFINITY];
        for vertex in 0..vertices {
            for (number, step) in self.steps.iter().enumerate() {
                words[number] = match *step {
                    Step::Of(expr) => expr.value(&mut |step| words[step])?,
                    Step::From(Outside::Attribute { slot, lane }) => {
                        attribute(slot, vertex)[usize::from(lane)].to_bits()
                    }
                    Step::From(Outside::Uniform(word)) => {
                        uniforms.get(usize::from(word))?.to_bits()
                    }
                    Step::From(Outside::Element {
                        first,
                        stride,
                        count,
                        index,
                    }) => {
                        let element = Some(words[index]).filter(|&e| e < u32::from(count));
                        let element = element.unwrap_or(0) as usize;
                        let word = usize::from(first) + element * usize::from(stride);
                        uniforms.get(word)?.to_bits()
                    }
                };
            }
            let [x, y, w] = self.results.map(|step| f32::from_bits(words[step]));
            if !(NEAREST..f32::INFINITY).contains(&w) {
                return None;
            }
            for (axis, value) in [x / w, y / w].into_iter().enumerate() {
                if !value.is_finite() {
                    return None;
                }
                found[axis] = found[axis].min(value);
                found[axis + 2] = found[axis + 2].max(value);
            }
        }
        (vertices != 0).then_some(found)
    }
}
