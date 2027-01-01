//! Evaluates the expression graph of a general shader for one pixel or
//! vertex, before or after optimization. Loops run the way `emit_loop` lays
//! them out. The code generator is not covered.
use super::{super::*, team::Thread};
use g31_bifrost::isa::Place;
use std::{collections::HashMap, ops::Range};

/// What one invocation reads.
#[derive(Default)]
pub(in crate::glsl::graphics) struct Env {
    /// Raw words of uniforms, uniform blocks, varyings and attributes. Each
    /// vector of a varying or an attribute takes four.
    pub named: HashMap<&'static str, Vec<u32>>,
    /// Integer position of the pixel.
    pub pixel: [u32; 2],
    /// The other two components of `gl_FragCoord`.
    pub depth: [f32; 2],
    /// Whether the pixel belongs to the back of a triangle.
    pub back: bool,
    /// Whether it is beside the triangle.
    pub helper: bool,
    pub point: [f32; 2],
    /// Only for compute shaders.
    pub thread: Option<Thread>,
}

#[derive(Debug, PartialEq)]
pub(super) struct Outcome {
    /// Raw words of all outputs, or None after `discard`.
    pub values: Option<Vec<u32>>,
}

/// Size of the test texture in both directions.
pub(super) const TEXELS: i32 = 16;
/// Its content as bytes.
pub(super) fn texel(x: i32, y: i32) -> [u8; 4] {
    let (x, y) = (x.rem_euclid(TEXELS), y.rem_euclid(TEXELS));
    [
        ((x * 7 + y * 13) % 32) as u8,
        (x ^ y) as u8,
        (x * 16 + y) as u8,
        255,
    ]
}

/// The words that a lookup gives for a texel.
pub(super) fn numbers(texels: TexelClass, [r, g, b, a]: [u8; 4]) -> [u32; 4] {
    [r, g, b, a].map(|byte| match texels {
        TexelClass::Float => (f32::from(byte) / 255.0).to_bits(),
        TexelClass::Uint => u32::from(byte),
        TexelClass::Sint => i32::from(byte as i8) as u32,
    })
}

struct Machine<'s, 'a> {
    shader: &'s Shader<'a>,
    env: &'s Env,
    /// Values of the current loop iteration, or outside of loops.
    known: Vec<Option<u32>>,
    outs: Vec<Option<Vec<u32>>>,
    /// Carried values of the loops that run, innermost last.
    carried: Vec<(usize, Vec<u32>)>,
    /// The last results of each access to memory.
    loaded: Vec<[u32; 4]>,
    /// The memory that the thread has for itself.
    private: Vec<u32>,
}

fn f(word: u32) -> f32 {
    f32::from_bits(word)
}

impl Machine<'_, '_> {
    fn named(&self, name: &str, word: usize) -> u32 {
        let words = self.env.named.get(name);
        *words
            .unwrap_or_else(|| panic!("no value for {name}"))
            .get(word)
            .unwrap_or_else(|| panic!("{name} has no word {word}"))
    }

    fn input(&mut self, slot: u16) -> u32 {
        let shader = self.shader;
        for u in &shader.general_uniforms {
            if let Some(first) = u.push_slot.map(u16::from)
                && (first..first + u.width as u16).contains(&slot)
            {
                return self.named(&u.name, usize::from(slot - first));
            }
        }
        match (shader.stage, slot) {
            (Stage::Vertex, ATTRIBUTE_BASE..ATTRIBUTE_END) => {
                let k = usize::from(slot - ATTRIBUTE_BASE);
                let input = &shader.general_attrs[k / 4];
                self.named(input.decl.name, 4 * usize::from(input.part) + k % 4)
            }
            (Stage::Fragment, GENERAL_VARYING_BASE..GENERAL_LOOKUP_BASE) => {
                let k = usize::from(slot - GENERAL_VARYING_BASE);
                let input = &shader.general_varyings_in[k / 4];
                self.named(input.decl.name, 4 * usize::from(input.part) + k % 4)
            }
            (_, GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END) => {
                let k = usize::from(slot - GENERAL_LOOKUP_BASE);
                self.sample(k / 4)[k % 4]
            }
            (_, GENERAL_FRAG_COORD_X) => (self.env.pixel[0] as f32 + 0.5).to_bits(),
            (_, GENERAL_FRAG_COORD_Y) => (self.env.pixel[1] as f32 + 0.5).to_bits(),
            (_, GENERAL_FRAG_COORD_Z) => self.env.depth[0].to_bits(),
            (_, GENERAL_FRAG_COORD_W) => self.env.depth[1].to_bits(),
            (_, GENERAL_FACING) => u32::from(self.env.back) << 9,
            // The upper half has other bits.
            (_, GENERAL_COVERAGE) => 1 << 20 | u32::from(!self.env.helper),
            (_, GENERAL_POINT_COORD..GENERAL_INSTANCE_ID) => {
                self.env.point[usize::from(slot - GENERAL_POINT_COORD)].to_bits()
            }
            (Stage::Fragment, GENERAL_ROW_SIGN) => 1.0f32.to_bits(),
            (_, GENERAL_LOOP_VAR_BASE..GENERAL_LOOP_OUT_BASE) => {
                let mut running = self.carried.iter().rev();
                let lane = running.find_map(|(id, values)| {
                    let lane = self.lane(*id, slot, |l| &l.phis)?;
                    Some(values[lane])
                });
                lane.expect("carried value outside its loop")
            }
            (_, GENERAL_LOOP_OUT_BASE..=GENERAL_LOOP_PLACEHOLDER) => {
                let id = shader.loop_of(Expr::Input(Type::F32, slot)).unwrap();
                if self.outs[id].is_none() {
                    let values = self.run(id);
                    self.outs[id] = Some(values);
                }
                let lane = self.lane(id, slot, |l| &l.outs).unwrap();
                self.outs[id].as_ref().unwrap()[lane]
            }
            (Stage::Compute, GENERAL_THREAD_BASE..) => {
                let thread = self.env.thread.as_ref().unwrap();
                thread.words[usize::from(slot - GENERAL_THREAD_BASE)]
            }
            (_, GENERAL_ACT_BASE..) => {
                let k = usize::from(slot - GENERAL_ACT_BASE);
                self.loaded[k / 4][k % 4]
            }
            _ => panic!("input slot {slot} is not modelled"),
        }
    }

    fn lane(
        &self,
        id: usize,
        slot: u16,
        nodes: impl Fn(&GeneralLoop) -> &Vec<usize>,
    ) -> Option<usize> {
        nodes(&self.shader.general_loops[id])
            .iter()
            .position(|&n| matches!(self.shader.nodes[n], Expr::Input(_, s) if s == slot))
    }

    fn sample(&mut self, k: usize) -> [u32; 4] {
        let lookup = self.shader.lookups[k];
        let [u, v] = lookup.uv.map(|n| self.node(n));
        let mut texels = TexelClass::Float;
        let at = match lookup.kind {
            // There is only one level.
            lookups::LookupKind::Sample2D
            | lookups::LookupKind::Bias { .. }
            | lookups::LookupKind::Lod { .. } => {
                [u, v].map(|w| (f(w) * TEXELS as f32).floor() as i32)
            }
            lookups::LookupKind::Fetch { layer: None, .. } => [u as i32, v as i32],
            lookups::LookupKind::Any(lookups::Access {
                cube: true,
                offset: None,
                reference: None,
                ..
            }) => {
                // The upper bits that the side takes the place of.
                const BITS: u32 = 1 << 29;
                let place = [f(u & (BITS - 1) | BITS), f(v)];
                let inside = place.iter().all(|at| (0.0..=1.0).contains(at));
                assert!(inside, "{place:?} is not on a side");
                let [x, y] = place.map(|at| ((at * TEXELS as f32) as i32).min(TEXELS - 1));
                return [u / BITS, x as u32, y as u32, 0];
            }
            lookups::LookupKind::Any(lookups::Access {
                task,
                texels: class,
                offset: None,
                z: None,
                layer: None,
                reference: None,
                cube: false,
                ..
            }) => {
                texels = class;
                match task {
                    lookups::Task::Fetch => [u as i32, v as i32],
                    lookups::Task::Filter => [u, v].map(|w| (f(w) * TEXELS as f32).floor() as i32),
                    lookups::Task::Gather(component) => {
                        let [x, y] = [u, v].map(|w| (f(w) * TEXELS as f32 - 0.5).floor() as i32);
                        return [[0, 0], [1, 0], [0, 1], [1, 1]].map(|[right, up]| {
                            numbers(class, texel(x + right, y + up))[usize::from(component)]
                        });
                    }
                    lookups::Task::Level { .. } => panic!("levels are not modelled"),
                }
            }
            kind => panic!("{kind:?} is not modelled"),
        };
        numbers(texels, texel(at[0], at[1]))
    }

    fn run(&mut self, id: usize) -> Vec<u32> {
        let l = self.shader.general_loops[id].clone();
        let effects = self.shader.has_effects(l.acts.clone());
        let mut values: Vec<u32> = l.init.iter().map(|&n| self.node(n)).collect();
        let outside = (self.known.clone(), self.outs.clone());
        for trip in 0.. {
            assert!(trip < 10_000, "a loop does not end");
            self.known.fill(None);
            self.outs.clone_from(&outside.1);
            self.carried.push((id, values.clone()));
            let broken = |m: &mut Self| l.broken.is_some_and(|b| f(m.node(b)) > 0.0);
            // Loads alone can come at any time. The test may need them.
            if !effects {
                self.act(l.acts.clone(), Some(id));
            }
            if f(self.node(l.cond)) <= 0.0 || (l.early_break && broken(self)) {
                self.carried.pop();
                break;
            }
            if effects {
                self.act(l.acts.clone(), Some(id));
            }
            values = l.next.iter().map(|&n| self.node(n)).collect();
            let last = !l.early_break && broken(self);
            self.carried.pop();
            if last {
                break;
            }
        }
        (self.known, self.outs) = outside;
        values
    }

    /// Do what the source code does to memory, in its order.
    fn act(&mut self, range: Range<usize>, inside: Option<usize>) {
        let mut k = range.start;
        while k < range.end {
            if let Some(id) = self.shader.loop_around(k, inside) {
                let values = self.run(id);
                self.outs[id] = Some(values);
                k = self.shader.general_loops[id].acts.end;
                continue;
            }
            let act = self.shader.compute.acts[k];
            if act.guard.is_none_or(|guard| f(self.node(guard)) > 0.0) {
                // Those that only wait have no address.
                let words: Vec<_> = act.sources().map(|n| self.node(n)).collect();
                let address = words.first().copied().unwrap_or(0);
                let data: Vec<_> = words.into_iter().skip(1).collect();
                if act.memory == Place::Private {
                    self.loaded[k] = self.own_memory(act.deed, address, &data);
                    k += 1;
                    continue;
                }
                let thread = self.env.thread.as_ref().unwrap();
                self.loaded[k] = thread.act(act.deed, act.memory, address, data);
            }
            k += 1;
        }
    }

    fn own_memory(&mut self, deed: Deed, address: u32, data: &[u32]) -> [u32; 4] {
        assert!(address.is_multiple_of(4), "address of a word");
        let at = address as usize / 4;
        let mut found = [0; 4];
        match deed {
            Deed::Load(words) => {
                let words = usize::from(words);
                found[..words].copy_from_slice(&self.private[at..at + words]);
            }
            Deed::Store(words) => {
                let words = usize::from(words);
                self.private[at..at + words].copy_from_slice(&data[..words]);
            }
            other => panic!("{other:?} in private memory"),
        }
        found
    }

    fn node(&mut self, id: usize) -> u32 {
        if let Some(word) = self.known[id] {
            return word;
        }
        let word = match self.shader.nodes[id] {
            Expr::Input(_, slot) => self.input(slot),
            Expr::UniformLoad {
                base_word,
                dynamic_index,
                stride_words,
                lane,
                array_len,
            } => {
                if base_word >= GENERAL_UBO_TAG {
                    let slice = usize::from(base_word - GENERAL_UBO_TAG);
                    let slice = self.shader.general_ubo_slices[slice];
                    let element = dynamic_index.map_or(0, |i| self.node(i));
                    // The GPU reads the first element for all others.
                    let element = if element < u32::from(array_len) {
                        element as usize
                    } else {
                        0
                    };
                    let word = usize::from(slice.word)
                        + element * usize::from(stride_words)
                        + usize::from(lane);
                    let name = self.shader.blocks.block_name(slice.block).unwrap();
                    return self.named(&name, word);
                }
                let u = &self.shader.general_uniforms[usize::from(base_word)];
                let element = dynamic_index.map_or(0, |i| self.node(i) as usize);
                self.named(&u.name, element * u.width + usize::from(lane))
            }
            node => node
                .value(&mut |id| self.node(id))
                .unwrap_or_else(|| panic!("{node:?} is not modelled")),
        };
        self.known[id] = Some(word);
        word
    }
}

pub(super) fn run(shader: &Shader<'_>, env: &Env) -> Outcome {
    let mut m = Machine {
        shader,
        env,
        known: vec![None; shader.nodes.len()],
        outs: vec![None; shader.general_loops.len()],
        carried: Vec::new(),
        loaded: vec![[0; 4]; shader.compute.acts.len()],
        private: vec![0x7fc0_beef; shader.compute.private_bytes.div_ceil(4) as usize],
    };
    m.act(0..shader.compute.acts.len(), None);
    for d in &shader.discards {
        let (a, b) = (f(m.node(d.left)), f(m.node(d.right)));
        let hit = match d.cmp {
            DiscardComparison::Equal => a == b,
            DiscardComparison::NotEqual => a != b,
            DiscardComparison::Less => a < b,
            DiscardComparison::LessEqual => a <= b,
        };
        if hit {
            return Outcome { values: None };
        }
    }
    let mut roots = Vec::new();
    if shader.stage == Stage::Vertex {
        roots.extend_from_slice(&shader.main.idx[..shader.main.len]);
        for value in shader.general_varyings_out.iter().map(|v| &v.value) {
            roots.extend(value.iter().flat_map(|v| v.idx[..v.len].to_vec()));
        }
        roots.extend(shader.point_size);
    } else {
        for value in shader.outputs.values() {
            roots.extend_from_slice(&value.idx[..value.len]);
        }
        roots.extend(shader.frag_depth);
        roots.extend(shader.sample_mask);
    }
    Outcome {
        values: Some(roots.into_iter().map(|n| m.node(n)).collect()),
    }
}

/// Compile, and check that optimization keeps the meaning for all of `envs`.
/// Returns the outputs as floats.
pub(in crate::glsl::graphics) fn outputs(
    stage: Stage,
    source: &str,
    envs: &[Env],
) -> Vec<Option<Vec<f32>>> {
    let shader =
        compile_general_shader(stage, source).unwrap_or_else(|e| panic!("{e:?}\n{source}"));
    let expected = evaluate(&shader, source, envs);
    // The same with variables in memory.
    for attempt in 1..ATTEMPTS.len() {
        let shader = compile_once(stage, source, false, attempt);
        let shader = shader.unwrap_or_else(|e| panic!("attempt {attempt}: {e:?}\n{source}"));
        let found = evaluate(&shader, source, envs);
        let same = found.iter().zip(&expected).all(|pair| match pair {
            (Some(a), Some(b)) => a.iter().zip(b).all(|(a, b)| {
                let close = (a - b).abs() <= 1e-4 * a.abs().max(1.0);
                a.to_bits() == b.to_bits() || close
            }),
            (None, None) => true,
            _ => false,
        });
        assert!(
            same,
            "attempt {attempt}: {found:?} instead of {expected:?}\n{source}"
        );
    }
    expected
}

/// The same for a shader that has been compiled from `source`.
pub(in crate::glsl::graphics) fn evaluate(
    shader: &Shader<'_>,
    source: &str,
    envs: &[Env],
) -> Vec<Option<Vec<f32>>> {
    // The optimizer gives up on some large shaders.
    let optimized = opt::optimize(shader);
    let floats = |o: Outcome| {
        o.values
            .map(|v| v.into_iter().map(f32::from_bits).collect::<Vec<_>>())
    };
    envs.iter()
        .map(|env| {
            let plain = floats(run(shader, env));
            let fast = floats(run(optimized.as_ref().unwrap_or(shader), env));
            let close = match (&plain, &fast) {
                (None, None) => true,
                (Some(a), Some(b)) => a.iter().zip(b).all(|(a, b)| {
                    // The words of integers can look like no number at all.
                    a.to_bits() == b.to_bits() || (a - b).abs() <= 1e-4 * a.abs().max(1.0)
                }),
                _ => false,
            };
            assert!(close, "optimizer: {plain:?} became {fast:?}\n{source}");
            plain
        })
        .collect()
}
