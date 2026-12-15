//! GLES 3.20 tessellation shader interfaces. The control stage runs once
//! per output control point. Evaluation reuses a typed DAG for every
//! coordinate supplied by the primitive generator.
use super::{
    Diagnostic, Parser, Result, error,
    geometry::{
        Counter,
        expr::{Access, Alu, Data, Expression, Ops, Ty},
        stream::remainder,
    },
};
use g31_bifrost::polygon::{Builder, Kernel, Value as V};
mod graph;
mod syntax;
use graph::Graph;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Domain {
    Triangles,
    Quads,
    Isolines,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Spacing {
    Equal,
    Even,
    Odd,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Mode {
    pub domain: Domain,
    pub spacing: Spacing,
    pub clockwise: bool,
    pub points: bool,
}

#[derive(Debug)]
#[non_exhaustive]
pub struct Control {
    pub vertices: u32,
    pub counter: Option<Counter>,
    pub level_limit: u32,
    expr: Graph,
}

#[derive(Debug)]
#[non_exhaustive]
pub struct Evaluation {
    pub mode: Mode,
    pub varying: Option<String>,
    pub flat: bool,
    pub writes_point_size: bool,
    expr: Graph,
}

pub fn control(source: &str) -> Result<Control> {
    let (h, expr) = syntax::shader(source, true)?;
    Ok(Control {
        vertices: h.vertices,
        counter: h.counter.map(|(block, name)| Counter {
            block: block.into(),
            name: name.into(),
            binding: 0,
        }),
        level_limit: expr.level_limit(),
        expr,
    })
}
impl Control {
    pub fn kernel(&self, input_vertices: u32) -> Result<Kernel> {
        if !(1..=32).contains(&input_vertices) {
            return Err(error(1, "input patch size out of range"));
        }
        let backend = |e| Diagnostic {
            line: 1,
            reason: "control shader lowering failed",
            lowering: Some(crate::Error::Encoding(e)),
        };
        let b = Builder::new(input_vertices * 16, 48, self.vertices).map_err(backend)?;
        if self.counter.is_some() {
            b.atomic_increment()
        }
        let patch = remainder(&b, b.add(b.group_x(), b.uniform(0)), b.uniform(1));
        let nodes = self
            .expr
            .instantiate(&b, input_vertices, patch, None, self.vertices)?;
        let zero = b.literal(0.);
        let levels = self.expr.levels.map(|at| {
            let value = at.map_or_else(|| b.literal(1.), |index| nodes[index]);
            b.eq(b.local_x(), zero, value, zero)
        });
        b.store4(0, self.expr.position.map(|i| nodes[i]));
        b.store4(16, [levels[0], levels[1], levels[2], levels[3]]);
        b.store4(32, [levels[4], levels[5], patch, zero]);
        b.finish().map_err(backend)
    }
}
pub fn evaluation(source: &str) -> Result<Evaluation> {
    let (h, expr) = syntax::shader(source, false)?;
    Ok(Evaluation {
        mode: h.mode.ok_or(error(1, "missing evaluation mode"))?,
        varying: h.varying.map(String::from),
        flat: h.flat,
        writes_point_size: expr.size.is_some(),
        expr,
    })
}
impl Evaluation {
    pub fn emit(&self, b: &Builder, vertices: u32, coords: [V; 3]) -> Result<[[V; 4]; 3]> {
        let patch = b.load(40);
        let nodes = self.expr.instantiate(b, vertices, patch, Some(coords), 0)?;
        let zero = b.literal(0.);
        Ok([
            self.expr.position.map(|i| nodes[i]),
            self.expr.varying.map_or([zero; 4], |v| v.map(|i| nodes[i])),
            [
                self.expr.size.map_or_else(|| b.literal(1.), |i| nodes[i]),
                patch,
                zero,
                zero,
            ],
        ])
    }
}
