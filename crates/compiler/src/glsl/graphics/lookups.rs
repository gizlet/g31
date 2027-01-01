//! Source-order texture accesses. The first result retains the four
//! legacy input slots, so unmodified one-sample programs stay on the
//! original emitter. Further results never alias uniform or system slots.
use super::*;

pub(super) const UV: u16 = 86;
pub(super) const ALL: u128 = 15 | (0xfff_u128 << 74);
const LIMIT: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ArrayLod {
    Implicit,
    Zero,
    Bias(usize),
    Explicit(usize),
    Steps(Steps),
}

/// How far the position moves to the next pixel in x, and to that in y. The
/// level follows from that.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Steps {
    pub plane: [[usize; 2]; 2],
    /// The third coordinate of a volume.
    pub z: Option<[usize; 2]>,
}
impl Steps {
    /// In the order in which the texture unit takes them.
    pub fn nodes(&mut self) -> impl Iterator<Item = &mut usize> {
        let [x, y] = &mut self.plane;
        let [z_x, z_y] = self.z.as_mut().map_or([None, None], |z| {
            let [x, y] = z;
            [Some(x), Some(y)]
        });
        x.iter_mut().chain(z_x).chain(y).chain(z_y)
    }
}

/// What has to become of a number before the texture unit takes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Form {
    /// A level as fixed point with eight bits behind the point.
    Level,
    /// The level of a texel, in the same place.
    Texel,
    /// A layer, from the nearest number.
    Layer,
}

/// What the texture unit does at a position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Task {
    Filter,
    /// Get one texel. The coordinates and the level are integers.
    Fetch,
    /// Get this component of the four texels that a filter would mix.
    Gather(u8),
    /// Tell which level a filter would take, in steps of 1/256. It can be one
    /// that the texture has, or lie beyond those.
    Level {
        existing: bool,
    },
}
impl Task {
    /// Whether the level depends on the neighbors of a pixel.
    fn implicit(self, lod: ArrayLod) -> bool {
        match self {
            Self::Filter => matches!(lod, ArrayLod::Implicit | ArrayLod::Bias(_)),
            Self::Level { .. } => true,
            Self::Fetch | Self::Gather(_) => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LookupKind {
    Sample2D,
    Volume {
        z: usize,
    },
    Shadow {
        reference: usize,
    },
    Bias {
        bias: usize,
    },
    Lod {
        lod: usize,
    },
    Fetch {
        lod: usize,
        layer: Option<usize>,
    },
    /// Without `ArrayLod::Steps`.
    Array {
        layer: usize,
        lod: ArrayLod,
    },
    /// Every other combination.
    Any(Access),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Access {
    /// Third coordinate of a volume.
    pub z: Option<usize>,
    /// Depth to compare with.
    pub reference: Option<usize>,
    /// Layer as a floating-point number, or as an integer to get a texel.
    pub layer: Option<usize>,
    pub lod: ArrayLod,
    /// Whole texels for each axis, a byte each.
    pub offset: Option<u32>,
    pub task: Task,
    /// The first coordinate has the side of a cube in its upper three bits.
    pub cube: bool,
    /// What the registers get.
    pub texels: TexelClass,
}
impl LookupKind {
    /// The same with a field for everything.
    pub fn access(self) -> Access {
        let plain = Access::PLAIN;
        match self {
            Self::Sample2D => plain,
            Self::Volume { z } => Access {
                z: Some(z),
                ..plain
            },
            Self::Shadow { reference } => Access {
                reference: Some(reference),
                ..plain
            },
            Self::Bias { bias } => Access {
                lod: ArrayLod::Bias(bias),
                ..plain
            },
            Self::Lod { lod } => Access {
                lod: ArrayLod::Explicit(lod),
                ..plain
            },
            Self::Fetch { lod, layer } => Access {
                lod: ArrayLod::Explicit(lod),
                layer,
                task: Task::Fetch,
                ..plain
            },
            Self::Array { layer, lod } => Access {
                layer: Some(layer),
                lod,
                ..plain
            },
            Self::Any(access) => access,
        }
    }
}
impl Access {
    /// Nothing but two coordinates.
    pub const PLAIN: Self = Self {
        z: None,
        reference: None,
        layer: None,
        lod: ArrayLod::Implicit,
        offset: None,
        task: Task::Filter,
        cube: false,
        texels: TexelClass::Float,
    };
    fn nodes(&mut self) -> impl Iterator<Item = &mut usize> {
        let (lod, steps) = match &mut self.lod {
            ArrayLod::Implicit | ArrayLod::Zero => (None, None),
            ArrayLod::Bias(v) | ArrayLod::Explicit(v) => (Some(v), None),
            ArrayLod::Steps(steps) => (None, Some(steps.nodes())),
        };
        let coordinates = [&mut self.z, &mut self.reference, &mut self.layer];
        let steps = steps.into_iter().flatten();
        coordinates.into_iter().flatten().chain(lod).chain(steps)
    }
}

/// The word that tells the texture unit what to do.
pub(super) struct Operation {
    pub task: Task,
    pub cube: bool,
    pub volume: bool,
    pub array: bool,
    pub shadow: bool,
    pub offset: bool,
    pub lod: ArrayLod,
    pub texels: TexelClass,
}
impl Operation {
    /// Whether the level depends on the neighbors of a pixel.
    pub fn implicit(&self) -> bool {
        self.task.implicit(self.lod)
    }

    /// The fields from the lowest bit: sampler, texture, both immediate,
    /// operation, offset, comparison, array, dimension, level, number format
    /// and mask.
    pub fn encode(&self, unit: u8) -> u32 {
        let unit = u32::from(unit);
        let (operation, level) = match (self.task, self.lod) {
            (Task::Level { .. }, _) => (5, 0),
            (Task::Gather(component), _) => (6, 4 + u32::from(component)),
            (Task::Fetch, _) => (6, 1),
            (_, ArrayLod::Implicit) => (7, 7),
            (_, ArrayLod::Zero) => (7, 6),
            (_, ArrayLod::Bias(_)) => (7, 5),
            (_, ArrayLod::Explicit(_) | ArrayLod::Steps(_)) => (7, 4),
        };
        let dimension = match (self.cube, self.volume) {
            (true, _) => 0,
            (_, true) => 3,
            _ => 2,
        };
        // Mesa pan_nir_lower_tex.c, bi_texture_format.
        let number = match self.texels {
            TexelClass::Float => 4,
            TexelClass::Uint => 14,
            TexelClass::Sint => 15,
        };
        // For a level there are no depths, but the choice to go beyond them all.
        let shadow = match self.task {
            Task::Level { existing } => !existing,
            _ => self.shadow,
        };
        let mask = match self.task {
            Task::Level { .. } => 1,
            Task::Gather(_) => 15,
            // A comparison has only one result.
            _ if self.shadow => 1,
            _ => 15,
        };
        unit | unit << 4
            | 1 << 11
            | operation << 12
            | u32::from(self.offset) << 15
            | u32::from(shadow) << 16
            | u32::from(self.array) << 17
            | dimension << 18
            | level << 20
            | number << 24
            | mask << 28
    }
}

/// The word that has the texture unit find the level for `Steps`.
pub(super) fn steps_operation(unit: u8, volume: bool) -> u32 {
    let unit = u32::from(unit);
    (if volume { 0xf40d_c800 } else { 0xf409_c800 }) | unit | unit << 4
}

#[test]
fn operations_have_the_words_of_the_other_lookups() {
    let word = |volume, array, shadow, fetch, lod| {
        let operation = Operation {
            task: if fetch { Task::Fetch } else { Task::Filter },
            cube: false,
            volume,
            array,
            shadow,
            offset: false,
            lod,
            texels: TexelClass::Float,
        };
        operation.encode(0)
    };
    use ArrayLod::*;
    assert_eq!(word(false, false, false, false, Bias(0)), 0xf458_7800);
    assert_eq!(word(false, false, false, false, Explicit(0)), 0xf448_7800);
    assert_eq!(word(true, false, false, false, Implicit), 0xf47c_7800);
    assert_eq!(word(false, false, true, false, Implicit), 0x1479_7800);
    assert_eq!(word(false, true, false, false, Zero), 0xf46a_7800);
    assert_eq!(word(false, true, false, false, Implicit), 0xf47a_7800);
    assert_eq!(word(false, true, false, false, Bias(0)), 0xf45a_7800);
    assert_eq!(word(false, false, false, true, Explicit(0)), 0xf418_6800);
    assert_eq!(word(false, true, false, true, Explicit(0)), 0xf41a_6800);
    let cube = Operation {
        task: Task::Filter,
        cube: true,
        volume: false,
        array: false,
        shadow: true,
        offset: false,
        lod: Explicit(0),
        texels: TexelClass::Float,
    };
    assert_eq!(cube.encode(3), 0x1441_7833);
    let numbers = |texels| Operation {
        task: Task::Fetch,
        cube: false,
        shadow: false,
        texels,
        ..cube
    };
    assert_eq!(numbers(TexelClass::Uint).encode(0), 0xfe18_6800);
    assert_eq!(numbers(TexelClass::Sint).encode(0), 0xff18_6800);
    // The component takes the place of the level, and all four texels have a
    // result of their own.
    let gather = |component, shadow| {
        let operation = Operation {
            task: Task::Gather(component),
            cube: false,
            shadow,
            lod: Zero,
            ..cube
        };
        operation.encode(0)
    };
    assert_eq!(gather(0, false), 0xf448_6800);
    assert_eq!(gather(3, false), 0xf478_6800);
    assert_eq!(gather(0, true), 0xf449_6800);
    let level = |existing, volume| {
        let operation = Operation {
            task: Task::Level { existing },
            cube: false,
            volume,
            ..cube
        };
        operation.encode(0)
    };
    assert_eq!(level(true, false), 0x1408_5800);
    assert_eq!(level(false, true), 0x140d_5800);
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
    /// Whether the level depends on the neighbors of a pixel.
    pub fn implicit(&self) -> bool {
        use LookupKind::*;
        match self.kind {
            Sample2D | Volume { .. } | Shadow { .. } | Bias { .. } => true,
            Array { lod, .. } => Task::Filter.implicit(lod),
            Any(access) => access.task.implicit(access.lod),
            Lod { .. } | Fetch { .. } => false,
        }
    }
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
            LookupKind::Array { layer, lod } => {
                f(layer);
                match lod {
                    ArrayLod::Implicit | ArrayLod::Zero | ArrayLod::Steps(_) => {}
                    ArrayLod::Bias(v) | ArrayLod::Explicit(v) => f(v),
                }
            }
            LookupKind::Any(mut access) => access.nodes().for_each(|n| f(*n)),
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
            LookupKind::Array { layer, lod } => {
                *layer = f(*layer);
                match lod {
                    ArrayLod::Implicit | ArrayLod::Zero | ArrayLod::Steps(_) => {}
                    ArrayLod::Bias(v) | ArrayLod::Explicit(v) => *v = f(*v),
                }
            }
            LookupKind::Any(access) => access.nodes().for_each(|n| *n = f(*n)),
        }
    }
    /// The level and the layer, as far as the texture unit takes another number.
    pub fn for_each_form(&mut self, mut f: impl FnMut(&mut usize, Form)) {
        let (lod, layer, fetch) = match &mut self.kind {
            LookupKind::Bias { bias } => return f(bias, Form::Level),
            LookupKind::Lod { lod } => return f(lod, Form::Level),
            LookupKind::Fetch { lod, .. } => return f(lod, Form::Texel),
            LookupKind::Array { layer, lod } => (lod, Some(layer), false),
            LookupKind::Any(access) => {
                let fetch = access.task == Task::Fetch;
                (&mut access.lod, access.layer.as_mut(), fetch)
            }
            LookupKind::Sample2D | LookupKind::Volume { .. } | LookupKind::Shadow { .. } => return,
        };
        if let ArrayLod::Bias(level) | ArrayLod::Explicit(level) = lod {
            f(level, if fetch { Form::Texel } else { Form::Level });
        }
        // The layer of a texel is an integer already.
        if let Some(layer) = layer.filter(|_| !fetch) {
            f(layer, Form::Layer);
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
            .all(|(k, &id)| nodes[id] == Expr::Input(Type::F32, UV + k as u16))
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
            74 + 4 * (prior as u16 - 1)
        };
        let first = self.p.nodes.len();
        let mut out = Value::floats(4, 1);
        for (lane, index) in out.idx.iter_mut().enumerate().take(4) {
            *index = self
                .p
                .push(Expr::Input(Type::F32, base + lane as u16), line)?;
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
        for val in self.outputs.values().chain([&self.main]) {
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
