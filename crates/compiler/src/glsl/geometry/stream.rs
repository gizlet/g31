//! Each invocation builds independent point, line or triangle records.
//! Predicates guard both writes and history: a skipped EmitVertex must not
//! advance parity, and EndPrimitive resets only the current strip.
use super::{Result, error};
use g31_bifrost::polygon::{Builder, Value as V};

pub(super) type Quad = [V; 4];
pub(super) type Vertex = [Quad; 3];

pub(super) fn select(b: &Builder, active: V, yes: V, no: V) -> V {
    if yes == no || active == b.literal(1.) {
        yes
    } else if active == b.literal(0.) {
        no
    } else {
        b.gt(active, b.literal(0.), yes, no)
    }
}
pub(super) fn select_vec(b: &Builder, active: V, yes: Quad, no: Quad) -> Quad {
    std::array::from_fn(|i| select(b, active, yes[i], no[i]))
}
fn choose(b: &Builder, active: V, yes: Vertex, no: Vertex) -> Vertex {
    std::array::from_fn(|i| select_vec(b, active, yes[i], no[i]))
}

/// Integer IDs are exactly represented through 2^24. Binary long
/// division with an exact small integer divisor avoids approximate FRCP
/// when a batch starts midway through an instance.
pub(super) fn remainder(b: &Builder, x: V, divisor: V) -> V {
    let mut r = x;
    for i in (0..=24).rev() {
        let step = b.mul(divisor, b.literal((1u32 << i) as f32));
        r = b.ge(r, step, b.sub(r, step), r);
    }
    r
}

pub(super) struct Stream<'a> {
    b: &'a Builder,
    width: usize,
    data: Vec<Vertex>,
    limit: u32,
    pub id: V,
    pub invocation: V,
    emits: V,
    complete: V,
    length: V,
    odd: V,
    prev: [Vertex; 2],
    events: u32,
    work: usize,
}
impl<'a> Stream<'a> {
    pub fn new(b: &'a Builder, width: u32, slots: u32, limit: u32) -> Self {
        let zero = b.literal(0.);
        let one = b.literal(1.);
        let dead = [
            [zero, zero, b.literal(2.), one],
            [zero; 4],
            [one, zero, zero, zero],
        ];
        let id = remainder(b, b.add(b.group_x(), b.uniform(0)), b.uniform(1));
        Self {
            b,
            width: width as usize,
            data: vec![dead; (slots * width) as usize],
            limit,
            id,
            invocation: b.local_x(),
            emits: zero,
            complete: zero,
            length: zero,
            odd: zero,
            prev: [dead; 2],
            events: 0,
            work: 0,
        }
    }
    pub fn end(&mut self, guard: V) {
        let b = self.b;
        self.length = select(b, guard, b.literal(0.), self.length);
        self.odd = select(b, guard, b.literal(0.), self.odd);
    }
    pub fn emit(&mut self, guard: V, vertex: Vertex, line: usize) -> Result<()> {
        let b = self.b;
        let zero = b.literal(0.);
        let one = b.literal(1.);
        if guard == zero {
            return Ok(());
        }
        self.events += 1;
        // Bound compilation independently of hostile nesting or the
        // number of syntactic calls in mutually exclusive paths.
        let bound = self
            .events
            .saturating_sub(self.width as u32 - 1)
            .min(self.data.len() as u32 / self.width as u32);
        self.work += bound as usize * self.width;
        if self.events > 128 || self.work > 8192 {
            return Err(error(line, "geometry emission budget exceeded"));
        }
        let emit = b.gt(b.literal(self.limit as f32), self.emits, guard, zero);
        let ready = b.ge(self.length, b.literal((self.width - 1) as f32), emit, zero);
        let [a, c] = self.prev;
        let mut primitive = [vertex; 3];
        if self.width == 2 {
            primitive[0] = c;
        } else if self.width == 3 {
            primitive[0] = choose(b, self.odd, c, a);
            primitive[1] = choose(b, self.odd, a, c);
            self.odd = select(b, ready, b.sub(one, self.odd), self.odd);
        }
        for (i, output) in self
            .data
            .chunks_exact_mut(self.width)
            .take(bound as usize)
            .enumerate()
        {
            let at = b.eq(self.complete, b.literal(i as f32), ready, zero);
            for (dst, src) in output.iter_mut().zip(primitive) {
                *dst = choose(b, at, src, *dst)
            }
        }
        self.prev = [choose(b, emit, c, a), choose(b, emit, vertex, c)];
        self.emits = b.add(self.emits, emit);
        self.complete = b.add(self.complete, ready);
        self.length = b.add(self.length, emit);
        Ok(())
    }
    pub fn finish(self) {
        self.b
            .store4(0, [self.emits, self.complete, self.id, self.invocation]);
        for (i, vertex) in self.data.into_iter().enumerate() {
            for (j, row) in vertex.into_iter().enumerate() {
                self.b.store4((1 + i * 3 + j) as u32 * 16, row)
            }
        }
    }
}
