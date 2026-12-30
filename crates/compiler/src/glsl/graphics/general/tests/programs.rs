//! Random shaders whose result is known from evaluating their syntax tree. All
//! numbers stay small multiples of a quarter, so that every way to compute them
//! is exact.
use super::interp::texel;
use crate::graphics::Stage;
use std::fmt::Write;

pub(super) struct Random(pub u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }
}

enum Float {
    /// In quarters.
    Literal(i32),
    Variable(usize),
    Element(Box<Int>),
    Add(Box<Float>, Box<Float>),
    Subtract(Box<Float>, Box<Float>),
    Half(Box<Float>),
    Smaller(Box<Float>, Box<Float>),
    Larger(Box<Float>, Box<Float>),
    Magnitude(Box<Float>),
    FromInt(Box<Int>),
    Select(Box<Bool>, Box<Float>, Box<Float>),
    /// Channel of the test texture.
    Texel(Box<Int>, Box<Int>, usize),
    Call(Box<Float>, Box<Int>),
}

enum Int {
    Literal(i32),
    Variable(usize),
    /// Counter of an enclosing loop.
    Counter(usize),
    Add(Box<Int>, Box<Int>),
    Subtract(Box<Int>, Box<Int>),
    And(Box<Int>, i32),
    Divide(Box<Int>, i32),
    Remainder(Box<Int>, i32),
    Truncate(Box<Float>),
}

enum Bool {
    Less(Float, Float),
    AtMost(Int, Int),
    Equal(Int, Int),
    Both(Box<Bool>, Box<Bool>),
    Either(Box<Bool>, Box<Bool>),
    Not(Box<Bool>),
}

/// How a loop is written. All of them count up to `end`, with a body that
/// may leave earlier.
enum Header {
    /// `for` over a literal end.
    Literal(i32),
    /// `for` that counts down from a literal.
    Down(i32),
    /// `for` with an end that is computed before each iteration.
    Open(Int),
    While(Int),
    Do(Int),
    /// `for (;;)` with the test in the body.
    Bare(Int),
}

enum Statement {
    Set(usize, Float),
    SetElement(Int, Float),
    SetInt(usize, Int),
    /// Call a function with an `inout` parameter.
    Bump(usize, Float),
    Emit(Float, Float),
    If(Bool, Vec<Statement>, Vec<Statement>),
    /// The number names the counter.
    Loop(Header, usize, Vec<Statement>),
    /// Sections of labels, statements and whether they end with `break`.
    Switch(Int, Vec<(Vec<Option<i32>>, Vec<Statement>, bool)>),
    Break,
    Continue,
    Return(Option<Float>),
    Discard,
}

pub(super) struct Program {
    pub stage: Stage,
    helper: Vec<Statement>,
    helper_result: Float,
    main: Vec<Statement>,
}

const FLOATS: usize = 4;
const INTS: usize = 3;
const ELEMENTS: i32 = 4;

/// What a statement may use at its place.
#[derive(Clone, Copy)]
struct Place {
    in_helper: bool,
    in_loop: bool,
    in_switch: bool,
    counters: usize,
    depth: usize,
}

struct Maker<'r> {
    random: &'r mut Random,
    /// Texture lookups are limited, and so is the total size.
    texels: usize,
    loops: usize,
    stage: Stage,
}

impl Maker<'_> {
    fn float(&mut self, at: Place, depth: usize) -> Float {
        let choices = if depth == 0 { 3 } else { 14 };
        let one = |m: &mut Self| Box::new(m.float(at, depth.saturating_sub(1)));
        match self.random.below(choices) {
            0 => Float::Literal(self.random.below(33) as i32 - 16),
            1 | 2 => Float::Variable(self.random.below(FLOATS)),
            3 | 4 => Float::Add(one(self), one(self)),
            5 => Float::Subtract(one(self), one(self)),
            6 => Float::Half(one(self)),
            7 => Float::Smaller(one(self), one(self)),
            8 => Float::Larger(one(self), one(self)),
            9 => Float::Magnitude(one(self)),
            10 => Float::FromInt(Box::new(self.int(at, depth - 1))),
            11 => Float::Select(Box::new(self.bool(at, depth - 1)), one(self), one(self)),
            12 if self.texels > 0 => {
                self.texels -= 1;
                Float::Texel(
                    Box::new(self.int(at, depth - 1)),
                    Box::new(self.int(at, depth - 1)),
                    self.random.below(3),
                )
            }
            13 if !at.in_helper && self.random.chance(40) => {
                Float::Call(one(self), Box::new(self.int(at, depth - 1)))
            }
            _ => Float::Element(Box::new(self.int(at, depth - 1))),
        }
    }

    fn int(&mut self, at: Place, depth: usize) -> Int {
        let choices = if depth == 0 { 4 } else { 9 };
        let one = |m: &mut Self| Box::new(m.int(at, depth.saturating_sub(1)));
        match self.random.below(choices) {
            0 => Int::Literal(self.random.below(12) as i32 - 2),
            2 | 3 if at.counters > 0 => Int::Counter(self.random.below(at.counters)),
            1..=3 => Int::Variable(self.random.below(INTS)),
            4 => Int::Add(one(self), one(self)),
            5 => Int::Subtract(one(self), one(self)),
            6 => Int::And(one(self), self.random.below(16) as i32),
            7 => {
                let by = 1 + self.random.below(7) as i32;
                if self.random.chance(50) {
                    Int::Divide(one(self), by)
                } else {
                    Int::Remainder(one(self), by)
                }
            }
            _ => Int::Truncate(Box::new(self.float(at, depth - 1))),
        }
    }

    fn bool(&mut self, at: Place, depth: usize) -> Bool {
        let choices = if depth == 0 { 3 } else { 6 };
        let one = |m: &mut Self| Box::new(m.bool(at, depth.saturating_sub(1)));
        match self.random.below(choices) {
            0 => Bool::Less(self.float(at, 1), self.float(at, 1)),
            1 => Bool::AtMost(self.int(at, 1), self.int(at, 1)),
            2 => Bool::Equal(self.int(at, 1), self.int(at, 0)),
            3 => Bool::Both(one(self), one(self)),
            4 => Bool::Either(one(self), one(self)),
            _ => Bool::Not(one(self)),
        }
    }

    fn block(&mut self, at: Place, most: usize) -> Vec<Statement> {
        let count = 1 + self.random.below(most);
        (0..count).map(|_| self.statement(at)).collect()
    }

    fn statement(&mut self, at: Place) -> Statement {
        let inner = Place {
            depth: at.depth + 1,
            ..at
        };
        match self.random.below(if at.depth >= 4 { 8 } else { 16 }) {
            0..=3 => Statement::Set(self.random.below(FLOATS), self.float(at, 2)),
            4 => Statement::SetInt(self.random.below(INTS), self.int(at, 2)),
            5 => Statement::SetElement(self.int(at, 1), self.float(at, 2)),
            6 if !at.in_helper => Statement::Emit(self.float(at, 1), self.float(at, 1)),
            6 | 7 => Statement::Bump(self.random.below(FLOATS), self.float(at, 1)),
            8..=10 => {
                let mut then = self.block(inner, 2);
                // Leave from below a condition, or nothing else would run.
                if self.random.chance(35) {
                    then.push(match self.random.below(8) {
                        0 | 1 if at.in_loop && !at.in_switch => Statement::Break,
                        2..=4 if at.in_loop => Statement::Continue,
                        5 if !at.in_helper && self.stage == Stage::Fragment => Statement::Discard,
                        _ => Statement::Return(at.in_helper.then(|| self.float(at, 1))),
                    });
                }
                let other = if self.random.chance(45) {
                    self.block(inner, 2)
                } else {
                    Vec::new()
                };
                Statement::If(self.bool(at, 1), then, other)
            }
            11 => {
                let mut labels: Vec<_> = (0..4).map(Some).collect();
                labels.push(None);
                let mut sections = Vec::new();
                while !labels.is_empty() {
                    let mut group = vec![labels.swap_remove(self.random.below(labels.len()))];
                    if !labels.is_empty() && self.random.chance(30) {
                        group.push(labels.swap_remove(self.random.below(labels.len())));
                    }
                    let at = Place {
                        in_switch: true,
                        ..inner
                    };
                    sections.push((group, self.block(at, 2), self.random.chance(65)));
                }
                sections.truncate(1 + self.random.below(4));
                Statement::Switch(self.int(at, 1), sections)
            }
            _ if self.loops > 0 => {
                self.loops -= 1;
                let long = at.counters == 0 && self.random.chance(30);
                let most = if long { 63 } else { 7 };
                let end = |m: &mut Self| {
                    let end = m.int(at, 1);
                    Int::And(Box::new(end), most)
                };
                let header = match self.random.below(7) {
                    0 => Header::Literal(self.random.below(if long { 60 } else { 9 }) as i32),
                    1 => Header::Down(self.random.below(9) as i32),
                    2 | 3 => Header::Open(end(self)),
                    4 => Header::While(end(self)),
                    5 => Header::Do(end(self)),
                    _ => Header::Bare(end(self)),
                };
                let inside = Place {
                    in_loop: true,
                    in_switch: false,
                    counters: at.counters + 1,
                    ..inner
                };
                Statement::Loop(header, at.counters, self.block(inside, 3))
            }
            _ => Statement::Set(self.random.below(FLOATS), self.float(at, 2)),
        }
    }
}

impl Program {
    pub fn new(stage: Stage, textured: bool, random: &mut Random) -> Self {
        let texels = random.below(5);
        let mut maker = Maker {
            texels: if textured { texels } else { 0 },
            stage,
            loops: 1 + random.below(3),
            random,
        };
        let at = Place {
            in_helper: true,
            in_loop: false,
            in_switch: false,
            counters: 0,
            depth: 1,
        };
        let helper = maker.block(at, 3);
        let helper_result = maker.float(at, 2);
        let main = Place {
            in_helper: false,
            depth: 0,
            ..at
        };
        let count = 3 + maker.random.below(5);
        Self {
            stage,
            helper,
            helper_result,
            main: (0..count).map(|_| maker.statement(main)).collect(),
        }
    }

    /// The other shader, which passes on the position or the color.
    pub fn partner(&self) -> &'static str {
        match self.stage {
            Stage::Fragment => {
                "#version 300 es
                in vec2 p; void main() { gl_Position = vec4(p, 0.0, 1.0); }"
            }
            Stage::Vertex => {
                "#version 300 es
                precision highp float;
                flat in vec4 color; out vec4 result; void main() { result = color; }"
            }
        }
    }

    pub fn source(&self) -> String {
        let (interface, start, [x, y]) = match self.stage {
            Stage::Fragment => (
                "uniform sampler2D tex;\nout vec4 color;\n",
                "",
                ["gl_FragCoord.x", "gl_FragCoord.y"],
            ),
            Stage::Vertex => (
                "uniform sampler2D tex;\nin vec2 p;\nin vec2 at;\nflat out vec4 color;\n",
                "    gl_Position = vec4(p, 0.0, 1.0);\n",
                ["at.x", "at.y"],
            ),
        };
        let mut text =
            format!("#version 300 es\nprecision highp float;\nprecision highp int;\n{interface}");
        text.push_str(
            "vec4 pack(float a, float b) {
    a = clamp(a, -64.0, 64.0) * 4.0 + 256.0;
    b = clamp(b, -64.0, 64.0) * 4.0 + 256.0;
    float c = floor(a / 256.0), d = floor(b / 256.0);
    return vec4(a - c * 256.0, c, b - d * 256.0, d) / 255.0;
}
void bump(inout float x, float by) {
    if (by < 0.0) { x -= by; return; }
    x += by;
}
float helper(float f0, int i0) {
    float f1 = f0 - 2.0, f2 = 0.5, f3 = 0.0;
    int i1 = 1, i2 = i0 & 7;
    float a[4];
    a[0] = f0; a[1] = f1; a[2] = 1.0; a[3] = -3.0;
",
        );
        write(&mut text, &self.helper, 1);
        writeln!(text, "    return {};\n}}", self.helper_result).unwrap();
        write!(
            text,
            "void main() {{\n{start}    int i0 = int({x}), i1 = int({y}), i2 = (i0 * i1) & 15;\n"
        )
        .unwrap();
        text.push_str(
            "    float f0 = float(i0) * 0.25 - 1.0, f1 = float(i1) * 0.5, f2 = float(i0 ^ i1), f3 = 1.0;
    float a[4];
    a[0] = f0; a[1] = f1; a[2] = 1.0; a[3] = -3.0;
    color = pack(f3, f2);
",
        );
        write(&mut text, &self.main, 1);
        text.push_str(
            "    color = pack(f0 + a[0] + a[1], f1 + f2 + f3 + float(i0 + i1 + i2));\n}\n",
        );
        text
    }

    /// The bytes of the pixel, or None if it is discarded.
    pub fn run(&self, pixel: [i32; 2]) -> Option<[u8; 4]> {
        let [x, y] = pixel;
        let mut state = State {
            program: self,
            floats: [x as f32 * 0.25 - 1.0, y as f32 * 0.5, (x ^ y) as f32, 1.0],
            ints: [x, y, (x * y) & 15],
            elements: [x as f32 * 0.25 - 1.0, y as f32 * 0.5, 1.0, -3.0],
            counters: Vec::new(),
            color: pack(1.0, (x ^ y) as f32),
            result: 0.0,
        };
        match state.run(&self.main) {
            Flow::Discard => return None,
            Flow::Return => return Some(state.color),
            _ => {}
        }
        let [f0, f1, f2, f3] = state.floats;
        let ints: i32 = state.ints.iter().sum();
        Some(pack(
            f0 + state.elements[0] + state.elements[1],
            f1 + f2 + f3 + ints as f32,
        ))
    }
}

/// The values of `quarters` in a program with uniforms.
pub(super) const UNIFORMS: [f32; 17] = {
    let mut all = [0.0; 17];
    let mut i = 0;
    while i < all.len() {
        all[i] = i as f32 / 4.0;
        i += 1;
    }
    all
};

/// The same program with a uniform for each small number.
pub(super) fn with_uniforms(source: &str) -> String {
    let at = source.find("vec4 pack(").unwrap();
    let mut text = format!("{}uniform float quarters[17];\n", &source[..at]);
    let mut rest = &source[at..];
    while let Some(start) = rest.find(|c: char| c.is_ascii_digit()) {
        let end = rest[start..].find(|c: char| !c.is_ascii_digit() && c != '.');
        let end = end.map_or(rest.len(), |end| start + end);
        let (before, word) = (&rest[..start], &rest[start..end]);
        text.push_str(before);
        // Names have numbers, too.
        let name = before.ends_with(|c: char| c.is_ascii_alphabetic());
        match word.parse::<f32>() {
            Ok(v) if !name && word.contains('.') && v <= 4.0 && v.fract() * 4.0 % 1.0 == 0.0 => {
                write!(text, "quarters[{}]", v * 4.0).unwrap();
            }
            _ => text.push_str(word),
        }
        rest = &rest[end..];
    }
    text + rest
}

fn pack(a: f32, b: f32) -> [u8; 4] {
    let [a, b] = [a, b].map(|v| (v.clamp(-64.0, 64.0) * 4.0 + 256.0) as u32);
    [a as u8, (a >> 8) as u8, b as u8, (b >> 8) as u8]
}

#[derive(PartialEq)]
enum Flow {
    On,
    Break,
    Continue,
    Return,
    Discard,
}

struct State<'p> {
    program: &'p Program,
    floats: [f32; FLOATS],
    ints: [i32; INTS],
    elements: [f32; ELEMENTS as usize],
    counters: Vec<i32>,
    color: [u8; 4],
    result: f32,
}

/// Every assignment keeps its variable in a small range.
fn bounded(v: f32) -> f32 {
    v.clamp(-64.0, 64.0)
}

impl State<'_> {
    fn float(&self, e: &Float) -> f32 {
        match e {
            Float::Literal(quarters) => *quarters as f32 / 4.0,
            Float::Variable(i) => self.floats[*i],
            Float::Element(i) => self.elements[(self.int(i) & (ELEMENTS - 1)) as usize],
            Float::Add(a, b) => self.float(a) + self.float(b),
            Float::Subtract(a, b) => self.float(a) - self.float(b),
            Float::Half(a) => (self.float(a) * 2.0).floor() * 0.25,
            Float::Smaller(a, b) => self.float(a).min(self.float(b)),
            Float::Larger(a, b) => self.float(a).max(self.float(b)),
            Float::Magnitude(a) => self.float(a).abs(),
            Float::FromInt(i) => self.int(i) as f32,
            Float::Select(c, a, b) => {
                if self.bool(c) {
                    self.float(a)
                } else {
                    self.float(b)
                }
            }
            Float::Texel(x, y, channel) => {
                f32::from(texel(self.int(x) & 15, self.int(y) & 15)[*channel])
            }
            Float::Call(x, i) => {
                let x = bounded(self.float(x));
                let i = self.int(i) & 63;
                let mut inner = State {
                    program: self.program,
                    floats: [x, x - 2.0, 0.5, 0.0],
                    ints: [i, 1, i & 7],
                    elements: [x, x - 2.0, 1.0, -3.0],
                    counters: Vec::new(),
                    color: [0; 4],
                    result: 0.0,
                };
                if inner.run(&self.program.helper) == Flow::Return {
                    inner.result
                } else {
                    inner.float(&self.program.helper_result)
                }
            }
        }
    }

    fn int(&self, e: &Int) -> i32 {
        match e {
            Int::Literal(v) => *v,
            Int::Variable(i) => self.ints[*i],
            Int::Counter(i) => self.counters[*i],
            Int::Add(a, b) => self.int(a) + self.int(b),
            Int::Subtract(a, b) => self.int(a) - self.int(b),
            Int::And(a, mask) => self.int(a) & mask,
            Int::Divide(a, by) => (self.int(a) & 63) / by,
            Int::Remainder(a, by) => (self.int(a) & 63) % by,
            Int::Truncate(a) => self.float(a) as i32,
        }
    }

    fn bool(&self, e: &Bool) -> bool {
        match e {
            Bool::Less(a, b) => self.float(a) < self.float(b),
            Bool::AtMost(a, b) => self.int(a) <= self.int(b),
            Bool::Equal(a, b) => self.int(a) == self.int(b),
            Bool::Both(a, b) => self.bool(a) && self.bool(b),
            Bool::Either(a, b) => self.bool(a) || self.bool(b),
            Bool::Not(a) => !self.bool(a),
        }
    }

    fn run(&mut self, statements: &[Statement]) -> Flow {
        for s in statements {
            let flow = self.step(s);
            if flow != Flow::On {
                return flow;
            }
        }
        Flow::On
    }

    fn step(&mut self, s: &Statement) -> Flow {
        match s {
            Statement::Set(i, e) => self.floats[*i] = bounded(self.float(e)),
            Statement::SetElement(i, e) => {
                let i = (self.int(i) & (ELEMENTS - 1)) as usize;
                self.elements[i] = bounded(self.float(e));
            }
            Statement::SetInt(i, e) => self.ints[*i] = self.int(e) & 63,
            Statement::Bump(i, e) => {
                self.floats[*i] = bounded(self.floats[*i] + self.float(e).abs());
            }
            Statement::Emit(a, b) => self.color = pack(self.float(a), self.float(b)),
            Statement::If(c, then, other) => {
                let taken = if self.bool(c) { then } else { other };
                return self.run(taken);
            }
            Statement::Loop(header, _, body) => return self.repeat(header, body),
            Statement::Switch(selector, sections) => {
                let value = self.int(selector) & 7;
                let has =
                    |wanted: Option<i32>| sections.iter().position(|(l, ..)| l.contains(&wanted));
                let Some(first) = has(Some(value)).or_else(|| has(None)) else {
                    return Flow::On;
                };
                for (_, body, leave) in &sections[first..] {
                    match self.run(body) {
                        Flow::On if *leave => return Flow::On,
                        Flow::On => {}
                        Flow::Break => return Flow::On,
                        flow => return flow,
                    }
                }
            }
            Statement::Break => return Flow::Break,
            Statement::Continue => return Flow::Continue,
            Statement::Return(e) => {
                if let Some(e) = e {
                    self.result = self.float(e);
                }
                return Flow::Return;
            }
            Statement::Discard => return Flow::Discard,
        }
        Flow::On
    }

    fn repeat(&mut self, header: &Header, body: &[Statement]) -> Flow {
        let level = self.counters.len();
        self.counters.push(match header {
            Header::Down(from) => *from,
            _ => 0,
        });
        let mut first = true;
        let flow = loop {
            let count = self.counters[level];
            let more = match header {
                Header::Literal(end) => count < *end,
                Header::Down(_) => count > 0,
                Header::Do(end) => first || count < self.int(end),
                Header::Open(end) | Header::While(end) | Header::Bare(end) => count < self.int(end),
            };
            if !more {
                break Flow::On;
            }
            first = false;
            // The counter of `while` and `do` steps before the body.
            let early = matches!(header, Header::While(_) | Header::Do(_));
            if early {
                self.counters[level] += 1;
            }
            match self.run(body) {
                Flow::On | Flow::Continue => {}
                Flow::Break => break Flow::On,
                flow => break flow,
            }
            if !early {
                self.counters[level] += if matches!(header, Header::Down(_)) {
                    -1
                } else {
                    1
                };
            }
        };
        self.counters.truncate(level);
        flow
    }
}

fn write(text: &mut String, statements: &[Statement], depth: usize) {
    let pad = "    ".repeat(depth);
    for s in statements {
        let line = match s {
            Statement::Set(i, e) => format!("f{i} = clamp({e}, -64.0, 64.0);"),
            Statement::SetElement(i, e) => format!("a[{i} & 3] = clamp({e}, -64.0, 64.0);"),
            Statement::SetInt(i, e) => format!("i{i} = {e} & 63;"),
            Statement::Bump(i, e) => {
                format!("bump(f{i}, {e}); f{i} = clamp(f{i}, -64.0, 64.0);")
            }
            Statement::Emit(a, b) => format!("color = pack({a}, {b});"),
            Statement::Break => "break;".into(),
            Statement::Continue => "continue;".into(),
            Statement::Return(None) => "return;".into(),
            Statement::Return(Some(e)) => format!("return {e};"),
            Statement::Discard => "discard;".into(),
            Statement::If(c, then, other) => {
                writeln!(text, "{pad}if ({c}) {{").unwrap();
                write(text, then, depth + 1);
                if !other.is_empty() {
                    writeln!(text, "{pad}}} else {{").unwrap();
                    write(text, other, depth + 1);
                }
                "}".into()
            }
            Statement::Switch(selector, sections) => {
                writeln!(text, "{pad}switch ({selector} & 7) {{").unwrap();
                for (labels, body, leave) in sections {
                    for label in labels {
                        match label {
                            Some(v) => writeln!(text, "{pad}case {v}:"),
                            None => writeln!(text, "{pad}default:"),
                        }
                        .unwrap();
                    }
                    write(text, body, depth + 1);
                    if *leave {
                        writeln!(text, "{pad}    break;").unwrap();
                    }
                }
                "}".into()
            }
            Statement::Loop(header, level, body) => {
                let c = format!("c{level}");
                let (open, close) = match header {
                    Header::Literal(end) => (
                        format!("for (int {c} = 0; {c} < {end}; {c}++) {{"),
                        "}".into(),
                    ),
                    Header::Down(from) => (
                        format!("for (int {c} = {from}; {c} > 0; {c}--) {{"),
                        "}".into(),
                    ),
                    Header::Open(end) => (
                        format!("for (int {c} = 0; {c} < ({end}); {c}++) {{"),
                        "}".into(),
                    ),
                    Header::While(end) => (
                        format!("{{ int {c} = 0; while ({c} < ({end})) {{ {c}++;"),
                        "} }".into(),
                    ),
                    Header::Do(end) => (
                        format!("{{ int {c} = 0; do {{ {c}++;"),
                        format!("}} while ({c} < ({end})); }}"),
                    ),
                    Header::Bare(end) => (
                        format!("for (int {c} = 0;; {c}++) {{ if ({c} >= ({end})) break;"),
                        "}".into(),
                    ),
                };
                writeln!(text, "{pad}{open}").unwrap();
                write(text, body, depth + 1);
                close
            }
        };
        writeln!(text, "{pad}{line}").unwrap();
    }
}

impl std::fmt::Display for Float {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Float::Literal(q) if *q < 0 => write!(f, "(-{:?})", -*q as f32 / 4.0),
            Float::Literal(q) => write!(f, "{:?}", *q as f32 / 4.0),
            Float::Variable(i) => write!(f, "f{i}"),
            Float::Element(i) => write!(f, "a[{i} & 3]"),
            Float::Add(a, b) => write!(f, "({a} + {b})"),
            Float::Subtract(a, b) => write!(f, "({a} - {b})"),
            Float::Half(a) => write!(f, "(floor({a} * 2.0) * 0.25)"),
            Float::Smaller(a, b) => write!(f, "min({a}, {b})"),
            Float::Larger(a, b) => write!(f, "max({a}, {b})"),
            Float::Magnitude(a) => write!(f, "abs({a})"),
            Float::FromInt(i) => write!(f, "float({i})"),
            Float::Select(c, a, b) => write!(f, "({c} ? {a} : {b})"),
            Float::Texel(x, y, channel) => {
                let lane = ["r", "g", "b"][*channel];
                let at = format!("ivec2({x} & 15, {y} & 15)");
                write!(f, "floor(texelFetch(tex, {at}, 0).{lane} * 255.0 + 0.5)")
            }
            Float::Call(x, i) => write!(f, "helper(clamp({x}, -64.0, 64.0), {i} & 63)"),
        }
    }
}

impl std::fmt::Display for Int {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Int::Literal(v) if *v < 0 => write!(f, "({v})"),
            Int::Literal(v) => write!(f, "{v}"),
            Int::Variable(i) => write!(f, "i{i}"),
            Int::Counter(i) => write!(f, "c{i}"),
            Int::Add(a, b) => write!(f, "({a} + {b})"),
            Int::Subtract(a, b) => write!(f, "({a} - {b})"),
            Int::And(a, mask) => write!(f, "({a} & {mask})"),
            Int::Divide(a, by) => write!(f, "(({a} & 63) / {by})"),
            Int::Remainder(a, by) => write!(f, "(({a} & 63) % {by})"),
            Int::Truncate(a) => write!(f, "int({a})"),
        }
    }
}

impl std::fmt::Display for Bool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Bool::Less(a, b) => write!(f, "{a} < {b}"),
            Bool::AtMost(a, b) => write!(f, "{a} <= {b}"),
            Bool::Equal(a, b) => write!(f, "{a} == {b}"),
            Bool::Both(a, b) => write!(f, "(({a}) && ({b}))"),
            Bool::Either(a, b) => write!(f, "(({a}) || ({b}))"),
            Bool::Not(a) => write!(f, "!({a})"),
        }
    }
}
