//! A fixed upper bound on GPU lanes, with a dynamic tessellation level
//! for every edge. No input position or TCS result is evaluated on the CPU.
mod domain;
use crate::geometry::{Arena, Programs, Region, Stage, VERTEX, append_scan, kernels};
use crate::glsl::{
    geometry::Shader,
    tessellation::{Control, Domain, Evaluation, Mode, Spacing},
};
use g31_bifrost::{
    Error,
    polygon::{Builder, Kernel, Value},
};
use std::sync::Arc;
const HEADER: u32 = 16;
const CONTROL: u32 = 48;
const EXACT: u32 = 1 << 24;

pub fn primitive_width(mode: Mode) -> u32 {
    if mode.points {
        1
    } else if mode.domain == Domain::Isolines {
        2
    } else {
        3
    }
}

/// Maximum list size from a conservative bound on control-shader levels.
/// The logical patch record is shared by a power-of-two number of groups.
pub fn slots(mode: Mode, level_limit: u32) -> Result<u32, Error> {
    if !(1..=64).contains(&level_limit) {
        return Err(Error::InvalidExtent);
    }
    let n = match mode.spacing {
        Spacing::Equal => level_limit,
        Spacing::Even => level_limit.next_multiple_of(2),
        Spacing::Odd => (level_limit | 1).min(63),
    };
    let maximum = match mode.domain {
        Domain::Quads if mode.points => (n + 1) * (n + 1),
        Domain::Quads => 2 * n * n,
        Domain::Triangles if mode.points => 1 + (3 * n + 3 * n * n / 2) / 2,
        Domain::Triangles => 3 * n * n / 2,
        Domain::Isolines => level_limit * (n + u32::from(mode.points)),
    };
    Ok(if maximum <= 64 {
        maximum
    } else {
        maximum.next_power_of_two()
    })
}

/// Compile only the parameter-space generator. A diagnostic input record
/// is the first TCS output, with the four outer and two inner levels at
/// byte offsets 16 and 32. The same generator feeds the linked TES.
pub fn topology(mode: Mode, level_limit: u32) -> Result<Kernel, Error> {
    let b = domain::builder(mode, level_limit, CONTROL, 64)?;
    let out = domain::generate(&b, mode, level_limit)?;
    let zero = b.literal(0.);
    let one = b.literal(1.);
    let width = b.literal(primitive_width(mode) as f32);
    b.store4(
        0,
        [b.mul(out.valid, width), out.valid, b.load(40), out.slot],
    );
    for (i, [u, v, w]) in out.coords.into_iter().enumerate() {
        b.store4(
            16 + i as u32 * 16,
            [u, v, w, b.gt(out.valid, zero, one, zero)],
        );
    }
    b.finish()
}

#[derive(Debug)]
struct Geometry {
    counts: Kernel,
    scan: Kernel,
    rank: Kernel,
    shader: Arc<Kernel>,
}
#[derive(Debug)]
pub struct Pipeline {
    patches: u32,
    width: u32,
    control: Arc<Kernel>,
    evaluation: Arc<Kernel>,
    geometry: Option<Geometry>,
    programs: Arc<Programs>,
}

impl Pipeline {
    /// The native programs contain no patch buffer addresses. A linked
    /// program can reuse them when the number of patches in a draw changes.
    pub fn new(
        control: &Control,
        evaluation: &Evaluation,
        gs: Option<&Shader>,
        input_vertices: u32,
        patches: u32,
    ) -> Result<Self, Error> {
        if patches == 0
            || patches > 65535
            || !(1..=32).contains(&input_vertices)
            || !(1..=32).contains(&control.vertices)
        {
            return Err(Error::InvalidExtent);
        }
        let width = primitive_width(evaluation.mode);
        if gs.is_some_and(|s| {
            s.version != 320
                || s.input_vertices != width
                || s.counter.is_some() && control.counter.is_some()
        }) {
            return Err(Error::InvalidTarget);
        }
        let control_code = control
            .kernel(input_vertices)
            .map_err(|_| Error::InvalidJob)?;
        let evaluation_code = evaluate(evaluation, control.vertices, control.level_limit)?;
        let last = gs
            .map(|s| {
                s.tessellated_kernel()
                    .map(Arc::new)
                    .map_err(|_| Error::InvalidJob)
            })
            .transpose()?;
        Self::build(
            Arc::new(control_code),
            Arc::new(evaluation_code),
            last,
            gs.map_or(width, |s| s.output_vertices),
            patches,
        )
    }
    pub fn resized(&self, patches: u32) -> Result<Self, Error> {
        Self::build(
            self.control.clone(),
            self.evaluation.clone(),
            self.geometry.as_ref().map(|g| g.shader.clone()),
            self.width,
            patches,
        )
    }
    fn build(
        control: Arc<Kernel>,
        evaluation: Arc<Kernel>,
        gs: Option<Arc<Kernel>>,
        width: u32,
        patches: u32,
    ) -> Result<Self, Error> {
        if !(1..=3).contains(&width)
            || patches == 0
            || patches > 65535
            || control.uniform_words() != 2
            || evaluation.uniform_words() != 0
            || evaluation.uses_counter()
        {
            return Err(Error::InvalidExtent);
        }
        let slots = evaluation.local() * evaluation.groups_per_record();
        let n = patches
            .checked_mul(slots)
            .filter(|&n| n <= 65535)
            .ok_or(Error::InvalidExtent)?;
        let segments = n
            .checked_mul(gs.as_ref().map_or(1, |s| s.local()))
            .filter(|&n| n <= 65535)
            .ok_or(Error::InvalidExtent)?;
        let stride = gs.as_ref().unwrap_or(&evaluation).output_stride();
        let capacity = (stride - HEADER) / VERTEX;
        if capacity == 0
            || !capacity.is_multiple_of(width)
            || u64::from(segments) * u64::from(stride + HEADER) > u64::from(EXACT) * 4
        {
            return Err(Error::InvalidStride);
        }
        let geometry = if let Some(shader) = gs {
            let stride = evaluation.output_stride();
            if shader.input_stride() != stride
                || shader.uniform_words() != 0
                || shader.uses_counter() && control.uses_counter()
            {
                return Err(Error::InvalidTarget);
            }
            Some(Geometry {
                counts: kernels::counts(stride, (stride - HEADER) / VERTEX)?,
                scan: kernels::scan()?,
                rank: rank(n, stride)?,
                shader,
            })
        } else {
            None
        };
        let result = Self {
            patches,
            width,
            control,
            evaluation,
            geometry,
            programs: Programs::shared(segments, capacity, width)?,
        };
        if result.arenas().map(|(_, n)| u64::from(n)).sum::<u64>() > 128 << 20 {
            return Err(Error::InvalidExtent);
        }
        Ok(result)
    }
    pub fn patches(&self) -> u32 {
        self.patches
    }
    pub fn input_vertices(&self) -> u32 {
        self.control.input_stride() / 16
    }
    pub fn control_vertices(&self) -> u32 {
        self.control.local()
    }
    pub fn slots(&self) -> u32 {
        self.evaluation.groups_per_record() * self.evaluation.local()
    }
    pub fn tess_width(&self) -> u32 {
        (self.evaluation.output_stride() - HEADER) / VERTEX
    }
    pub fn invocations(&self) -> u32 {
        self.geometry.as_ref().map_or(1, |g| g.shader.local())
    }
    pub fn segments(&self) -> u32 {
        self.patches * self.slots() * self.invocations()
    }
    pub fn segment_stride(&self) -> u32 {
        self.geometry
            .as_ref()
            .map_or(self.evaluation.output_stride(), |g| {
                g.shader.output_stride()
            })
    }
    pub fn output_vertices(&self) -> u32 {
        self.width
    }
    pub fn capacity(&self) -> u32 {
        (self.segment_stride() - HEADER) / VERTEX
    }
    pub fn has_geometry(&self) -> bool {
        self.geometry.is_some()
    }
    pub fn uses_counter(&self) -> bool {
        self.control.uses_counter()
            || self
                .geometry
                .as_ref()
                .is_some_and(|g| g.shader.uses_counter())
    }
    pub fn arenas(&self) -> impl Iterator<Item = (Arena, u32)> {
        use Arena::*;
        let n = if self.has_geometry() {
            self.patches * self.slots()
        } else {
            0
        };
        let stride = self.evaluation.output_stride();
        [
            (Input, self.patches * self.control.input_stride()),
            (Control, self.patches * self.control_vertices() * CONTROL),
            (Evaluated, n * (stride + HEADER)),
            (RankA, n * HEADER),
            (RankB, if n > 2 { n * HEADER } else { 0 }),
            (Ranked, n * stride),
        ]
        .into_iter()
        .filter(|&(_, size)| size != 0)
        .chain(self.programs.arenas())
    }
    pub fn stages(
        &self,
        first_patch: u32,
        patches_per_instance: u32,
    ) -> Result<Vec<Stage<'_>>, Error> {
        use Arena::*;
        if !(1..=EXACT).contains(&patches_per_instance)
            || first_patch > EXACT - self.patches
            || self.has_geometry()
                && (!first_patch.is_multiple_of(patches_per_instance)
                    || !self.patches.is_multiple_of(patches_per_instance))
        {
            return Err(Error::InvalidUniform);
        }
        let patches = Region::start(Control, self.patches * self.control_vertices() * CONTROL);
        let n = self.patches * self.slots();
        let stride = self.evaluation.output_stride();
        let generated = Region::start(
            if self.has_geometry() {
                Evaluated
            } else {
                Segments
            },
            n * stride,
        );
        let mut stages = vec![
            Stage {
                kernel: &self.control,
                uniforms: vec![first_patch as f32, patches_per_instance as f32],
                groups: self.patches,
                input: Region::start(Input, self.patches * self.control.input_stride()),
                output: patches,
            },
            Stage {
                kernel: &self.evaluation,
                uniforms: vec![],
                groups: self.patches * self.evaluation.groups_per_record(),
                input: patches,
                output: generated,
            },
        ];
        if let Some(g) = &self.geometry {
            let prefix = append_scan(
                &mut stages,
                n,
                generated,
                [RankA, RankB],
                &g.counts,
                &g.scan,
            );
            let ranked = Region::start(Ranked, generated.bytes);
            let span = patches_per_instance
                .checked_mul(self.slots())
                .filter(|&n| n <= EXACT)
                .ok_or(Error::InvalidUniform)?;
            stages.push(Stage {
                kernel: &g.rank,
                uniforms: vec![span as f32],
                groups: n,
                input: Region::start(Evaluated, generated.bytes + prefix.bytes),
                output: ranked,
            });
            stages.push(Stage {
                kernel: &g.shader,
                uniforms: vec![],
                groups: n,
                input: ranked,
                output: Region::start(Segments, self.segments() * self.segment_stride()),
            });
        }
        self.programs.append(&mut stages);
        Ok(stages)
    }
}

/// A side-effect-free evaluation stage can be fused with primitive
/// generation. Inactive lanes cannot enter a following geometry shader.
fn evaluate(shader: &Evaluation, vertices: u32, limit: u32) -> Result<Kernel, Error> {
    let mode = shader.mode;
    let width = primitive_width(mode);
    let b = domain::builder(mode, limit, CONTROL * vertices, HEADER + width * VERTEX)?;
    let out = domain::generate(&b, mode, limit)?;
    let zero = b.literal(0.);
    b.store4(
        0,
        [
            b.mul(out.valid, b.literal(width as f32)),
            out.valid,
            b.load(40),
            out.slot,
        ],
    );
    let dead = [[2., 0., 0., 1.], [0.; 4], [1., 0., 0., 0.]];
    for (i, coords) in out.coords.into_iter().take(width as usize).enumerate() {
        let rows = shader
            .emit(&b, vertices, coords)
            .map_err(|_| Error::InvalidJob)?;
        for (j, values) in rows.into_iter().enumerate() {
            let data = std::array::from_fn(|lane| {
                b.gt(out.valid, zero, values[lane], b.literal(dead[j][lane]))
            });
            b.store4(HEADER + VERTEX * i as u32 + HEADER * j as u32, data);
        }
    }
    b.finish()
}

/// Correct any one-unit error introduced by the hardware reciprocal. All
/// inputs here are non-negative integers and all products fit 24 bits.
fn quotient(b: &Builder, x: Value, divisor: Value) -> Value {
    let d = b.max(b.literal(1.), divisor);
    let q = b.floor(b.mul(x, b.rcp(d)));
    let one = b.literal(1.);
    let q = b.gt(b.mul(q, d), x, b.sub(q, one), q);
    let up = b.add(q, one);
    b.ge(x, b.mul(up, d), up, q)
}

/// A TES may produce zero or more primitives per patch. An optional GS
/// sees only complete primitives in generation order, restarting per instance.
fn rank(records: u32, stride: u32) -> Result<Kernel, Error> {
    let b = Builder::new(stride + HEADER, stride, 1)?;
    let f = |n: u32| b.literal(n as f32);
    let i = b.group_x();
    let base = b.mul(i, f(stride / 4));
    let read = |n: u32| b.gather_word(b.add(base, f(n)));
    let valid = read(1);
    let count = |end: Value| {
        let at = b.fma(end, f(4), f(records * (stride / 4) - 3));
        b.gt(end, f(0), b.gather_word(at), f(0))
    };
    let span = b.uniform(0);
    let origin = b.mul(quotient(&b, i, span), span);
    let index = b.sub(count(i), count(origin));
    b.store4(0, [valid, index, f(0), f(0)]);
    for at in (HEADER..stride).step_by(16) {
        b.store4(at, std::array::from_fn(|j| read(at / 4 + j as u32)));
    }
    b.finish()
}
