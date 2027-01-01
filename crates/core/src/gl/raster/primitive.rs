//! Point, line and depth-bias parameters. Keep the requested sizes for
//! state queries and clamp the values only when encoding a draw.
use super::*;
use g31_linux::{DepthBias, MAX_LINE_WIDTH, MAX_POINT_SIZE, Primitive};

const POLYGON_MODE: u32 = 0xb40;
const GL_POINT: u32 = 0x1b00;
const GL_LINE: u32 = 0x1b01;
const FILL: u32 = 0x1b02;
const PROGRAM: u32 = 0x8642;
const POINT_SIZE: u32 = 0xb11;
const LINE_WIDTH: u32 = 0xb21;
const FADE: u32 = 0x8128;
const ORIGIN: u32 = 0x8ca0;
const LOWER: u32 = 0x8ca1;
const UPPER: u32 = 0x8ca2;
const PROVOKING: u32 = 0x8e4f;
const FIRST: u32 = 0x8e4d;
const LAST: u32 = 0x8e4e;
const OFFSET_FILL: u32 = 0x8037;
const OFFSET_LINE: u32 = 0x2a02;
const OFFSET_POINT: u32 = 0x2a01;

#[derive(Clone, Copy, PartialEq)]
pub(super) struct Shape {
    class: Primitive,
    modes: [u32; 2],
    point_size: f32,
    line_width: f32,
    fade: f32,
    lower_left: bool,
    program: bool,
    use_array: bool,
    first: bool,
    bias: DepthBias,
    fill_offset: bool,
    line_offset: bool,
    point_offset: bool,
}
impl Default for Shape {
    fn default() -> Self {
        Self {
            class: Primitive::Triangles,
            modes: [FILL; 2],
            point_size: 1.,
            line_width: 1.,
            fade: 1.,
            lower_left: false,
            program: false,
            use_array: false,
            first: false,
            bias: Default::default(),
            fill_offset: false,
            line_offset: false,
            point_offset: false,
        }
    }
}
impl Shape {
    #[inline]
    pub(super) fn set_triangles(&mut self) {
        self.class = Primitive::Triangles;
        self.use_array = false;
    }
    fn draw(&mut self, client: Client, class: Primitive, writes_size: bool) {
        self.class = class;
        self.use_array = writes_size && (client == Client::Es || self.program);
    }
    pub(super) fn restore_enable(&mut self, saved: Self) {
        self.program = saved.program;
        self.fill_offset = saved.fill_offset;
        self.line_offset = saved.line_offset;
        self.point_offset = saved.point_offset;
    }
    fn flag(&mut self, client: Client, token: u32) -> Result<&mut bool> {
        match token {
            OFFSET_FILL => Ok(&mut self.fill_offset),
            OFFSET_LINE if client == Client::Desktop => Ok(&mut self.line_offset),
            OFFSET_POINT if client == Client::Desktop => Ok(&mut self.point_offset),
            PROGRAM if client == Client::Desktop => Ok(&mut self.program),
            _ => Err(INVALID_ENUM),
        }
    }
    pub(super) fn apply(self, state: &mut RasterState) {
        state.primitive = self.class;
        state.first_provoking = self.first;
        state.primitive_size = match self.class {
            Primitive::Points => self.point_size.clamp(1., MAX_POINT_SIZE),
            Primitive::Lines => self.line_width.clamp(1., MAX_LINE_WIDTH),
            Primitive::Triangles => 1.,
        };
        state.programmable_point_size = self.use_array && self.class == Primitive::Points;
        state.point_coord_lower_left = self.lower_left;
        // Offset applies to polygons in the selected polygon mode. Native
        // GL_POINTS and GL_LINES are unaffected by all polygon offset enables.
        if self.class == Primitive::Triangles {
            state.depth_bias = self.fill_offset.then_some(self.bias);
        } else {
            state.cull_back = false;
            state.cull_front = false;
        }
    }
}
impl State {
    pub(in crate::gl) fn for_primitive(
        &self,
        client: Client,
        class: u32,
        writes_size: bool,
    ) -> Result<Self> {
        let mut s = self.clone();
        let class = match class {
            0 => Primitive::Points,
            1 => Primitive::Lines,
            4 => Primitive::Triangles,
            _ => return Err(INVALID_ENUM),
        };
        s.shape.draw(client, class, writes_size);
        Ok(s)
    }
    /// The state for a mesh whose colors go to `slots`.
    #[inline]
    pub(in crate::gl) fn for_mesh(
        &self,
        client: Client,
        primitive: Primitive,
        program: &g31_compiler::graphics::Program,
        slots: u8,
    ) -> Self {
        let mut s = self.capture_triangles(program.dual_source(), slots);
        if primitive != Primitive::Triangles {
            s.shape.draw(client, primitive, program.writes_point_size());
        }
        s
    }
    pub(in crate::gl) fn polygon_mode(&self) -> bool {
        self.shape.modes != [FILL; 2]
    }
    pub(in crate::gl) fn expands(&self) -> bool {
        self.shape.class == Primitive::Triangles && self.polygon_mode()
    }
    pub(in crate::gl) fn passes(&self) -> usize {
        if self.expands() && self.shape.modes[0] != self.shape.modes[1] {
            2
        } else {
            1
        }
    }
    /// Apply culling to the source polygon in logical window coordinates.
    /// The compute program outputs its final depth in [-W,W], so the
    /// pass-through raster shader must use the full [0,1] depth range.
    pub(in crate::gl) fn polygon_pass(
        &self,
        mut native: RasterState,
        side: usize,
        size: [u32; 2],
        depth: bool,
    ) -> (RasterState, Option<g31_compiler::polygon::Params>) {
        if !self.expands() {
            return (native, None);
        }
        if self.passes() == 2 {
            native.cull_front |= side == 1;
            native.cull_back |= side == 0;
        }
        let mut shape = self.shape;
        let offset = match shape.modes[side] {
            GL_LINE => {
                shape.class = Primitive::Lines;
                shape.line_offset
            }
            GL_POINT => {
                shape.class = Primitive::Points;
                shape.point_offset
            }
            _ => return (native, None),
        };
        let bias = if depth && offset {
            shape.bias
        } else {
            DepthBias::default()
        };
        let params = g31_compiler::polygon::Params {
            cull_front: native.cull_front,
            cull_back: native.cull_back,
            first_provoking: shape.first,
            front_ccw: self.winding == CCW,
            factor: bias.factor,
            units: bias.units,
            viewport: self.viewport.map_or(size, |v| [v[2] as u32, v[3] as u32]),
            depth_range: native.depth_range,
            edges: 7,
        };
        shape.apply(&mut native);
        native.depth_range = [0., 1.];
        native.depth_bias = None;
        (native, Some(params))
    }
    pub(in crate::gl) fn first_provoking(&self) -> bool {
        self.shape.first
    }
    pub(in crate::gl) fn primitive_vertices(&self) -> usize {
        self.shape.class.vertices()
    }
}

/// One representation for all glGet forms. The pair range pnames write
/// exactly two values even for a non-float destination.
pub(in crate::gl) fn values(
    c: &Binding,
    key: u32,
    mut put: impl FnMut(usize, f32),
) -> Result<bool> {
    if c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    let desktop = c.client == Client::Desktop;
    let mut shape = c.raster.shape;
    let value = match key {
        POLYGON_MODE if desktop => {
            put(0, shape.modes[0] as f32);
            put(1, shape.modes[1] as f32);
            return Ok(true);
        }
        0x846e | 0xb22 if key == 0x846e || desktop => {
            put(0, 1.);
            put(1, MAX_LINE_WIDTH);
            return Ok(true);
        }
        0x846d if !desktop || c.compatibility => {
            put(0, 1.);
            put(1, MAX_POINT_SIZE);
            return Ok(true);
        }
        0xb12 if desktop => {
            put(0, 1.);
            put(1, MAX_POINT_SIZE);
            return Ok(true);
        }
        0xb13 | 0xb23 if desktop => 0.0625,
        POINT_SIZE if desktop => shape.point_size,
        LINE_WIDTH => shape.line_width,
        0x8038 => shape.bias.factor,
        0x2a00 => shape.bias.units,
        FADE if desktop => shape.fade,
        ORIGIN if desktop => (if shape.lower_left { LOWER } else { UPPER }) as f32,
        PROVOKING if desktop && !c.compatibility => (if shape.first { FIRST } else { LAST }) as f32,
        PROGRAM | OFFSET_POINT | OFFSET_LINE | OFFSET_FILL => {
            u8::from(*shape.flag(c.client, key)?) as f32
        }
        _ => return Ok(false),
    };
    put(0, value);
    Ok(true)
}

#[derive(Clone, Copy)]
pub(in crate::gl) enum Change {
    Size(u32, f32),
    Bias(DepthBias),
    Enable(u32, bool),
    Origin(bool),
    First(bool),
    Polygon(u32, u32),
}
impl Change {
    pub(in crate::gl) fn apply(self, c: &mut Binding) -> Result<()> {
        let s = &mut c.raster.shape;
        match self {
            Self::Size(POINT_SIZE, v) => s.point_size = v,
            Self::Size(LINE_WIDTH, v) => s.line_width = v,
            Self::Size(FADE, v) => s.fade = v,
            Self::Size(..) => return Err(INVALID_ENUM),
            Self::Bias(b) => s.bias = b,
            Self::Origin(lower) => s.lower_left = lower,
            Self::First(first) => s.first = first,
            Self::Polygon(face, mode) => {
                if face != BACK {
                    s.modes[0] = mode
                }
                if face != FRONT {
                    s.modes[1] = mode
                }
            }
            Self::Enable(cap, on) => *s.flag(c.client, cap)? = on,
        }
        Ok(())
    }
    fn issue(self, c: &mut Binding) -> Result<()> {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if c.compatibility {
            super::super::legacy::primitive_change(c, self)
        } else {
            self.apply(c)
        }
    }
}
pub(super) fn flag(c: &mut Binding, cap: u32, update: Option<bool>) -> Result<Option<bool>> {
    if !matches!(cap, PROGRAM | OFFSET_POINT | OFFSET_LINE | OFFSET_FILL) {
        return Ok(None);
    }
    if let Some(v) = update {
        c.raster.shape.flag(c.client, cap)?;
        Change::Enable(cap, v).issue(c)?;
    }
    Ok(Some(*c.raster.shape.flag(c.client, cap)?))
}
extern "C" fn size<const PARAM: u32>(value: f32) {
    current(|c| {
        if PARAM == POINT_SIZE && c.client != Client::Desktop {
            return Err(INVALID_OPERATION);
        }
        if !value.is_finite() || value <= 0. {
            return Err(INVALID_VALUE);
        }
        Change::Size(PARAM, value).issue(c)
    })
}
extern "C" fn offset(factor: f32, units: f32) {
    current(|c| {
        if !factor.is_finite() || !(2. * units).is_finite() {
            return Err(INVALID_VALUE);
        }
        let clamp = 0.;
        Change::Bias(DepthBias {
            factor,
            units,
            clamp,
        })
        .issue(c)
    })
}
extern "C" fn polygon(face: u32, mode: u32) {
    current(|c| {
        if c.client != Client::Desktop || c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if !(face == BOTH || c.compatibility && matches!(face, FRONT | BACK))
            || !matches!(mode, GL_POINT | GL_LINE | FILL)
        {
            return Err(INVALID_ENUM);
        }
        Change::Polygon(face, mode).issue(c)
    })
}
extern "C" fn provoking(which: u32) {
    current(|c| {
        if c.client != Client::Desktop || c.compatibility {
            return Err(INVALID_OPERATION);
        }
        if !matches!(which, FIRST | LAST) {
            return Err(INVALID_ENUM);
        }
        Change::First(which == FIRST).issue(c)
    })
}
fn parameter(key: u32, read: impl FnOnce() -> Result<f32>) {
    current(|c| {
        if c.client != Client::Desktop || c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if !matches!(key, FADE | ORIGIN) {
            return Err(INVALID_ENUM);
        }
        let value = read()?;
        match key {
            FADE if value.is_finite() && value >= 0. => Change::Size(FADE, value),
            FADE => return Err(INVALID_VALUE),
            ORIGIN if value == LOWER as f32 || value == UPPER as f32 => {
                Change::Origin(value == LOWER as f32)
            }
            _ => return Err(INVALID_ENUM),
        }
        .issue(c)
    })
}
extern "C" fn point_f(key: u32, v: f32) {
    parameter(key, || Ok(v))
}
extern "C" fn point_i(key: u32, v: i32) {
    parameter(key, || Ok(v as f32))
}
unsafe extern "C" fn point_v<T: Copy + Into<f64>>(key: u32, p: *const T) {
    parameter(key, || {
        if p.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: both supported parameters consume exactly one scalar.
        Ok(unsafe { p.read_unaligned() }.into() as f32)
    })
}
pub(super) fn lookup(n: &[u8]) -> *const c_void {
    match n {
        b"glPolygonMode" => polygon as _,
        b"glPointSize" => size::<POINT_SIZE> as _,
        b"glLineWidth" => size::<LINE_WIDTH> as _,
        b"glPolygonOffset" => offset as _,
        b"glPointParameterf" => point_f as _,
        b"glPointParameterfv" => point_v::<f32> as _,
        b"glPointParameteri" => point_i as _,
        b"glPointParameteriv" => point_v::<i32> as _,
        b"glProvokingVertex" => provoking as _,
        _ => null(),
    }
}
