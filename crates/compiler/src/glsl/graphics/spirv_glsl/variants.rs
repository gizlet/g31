//! Re-link a translated shader only for exact, draw-uniform fragment branch
//! outcomes. Reflection and Vulkan descriptor validation use the base program.
use super::{Program, SpirvProgram, Stage, emit};
use crate::graphics::UniformGuard;
use std::sync::OnceLock;

// No floating-point values are cache keys. Each of the compiler's at most six
// guards contributes one bit, and unsuccessful attempts are remembered too.
#[derive(Debug, Default)]
pub(super) struct Variants(Box<[OnceLock<Option<Box<Variant>>>]>);

#[derive(Debug)]
struct Variant {
    program: Program,
    words: Vec<usize>,
    samplers: Vec<usize>,
}

impl Variants {
    pub(super) fn new(program: &Program) -> Self {
        let count = program.uniform_guards().len();
        if !(1..=6).contains(&count)
            || !program.blocks().blocks.is_empty()
            || program.may_discard()
            || program.writes_depth()
            || program.reads_tile()
            || program.dual_source()
            || program.output_mask() != 1
        {
            return Self::default();
        }
        Self((0..1usize << count).map(|_| OnceLock::new()).collect())
    }

    pub(super) fn enabled(&self) -> bool {
        !self.0.is_empty()
    }
}

fn outcomes(guards: &[UniformGuard], uniforms: &[f32]) -> Option<u8> {
    let mut mask = 0;
    for (i, guard) in guards.iter().enumerate() {
        let value = *uniforms.get(usize::from(guard.word))?;
        if guard.cmp <= 2 && (!value.is_finite() || value.is_subnormal()) {
            return None;
        }
        mask |= u8::from(guard.try_eval(value)?) << i;
    }
    Some(mask)
}

impl SpirvProgram {
    /// Choose a cached specialization after reading the draw's live uniforms.
    /// A sampler map indexes the already validated base descriptor array.
    pub fn select_fragment(&self, uniforms: &mut Vec<f32>) -> (&Program, Option<&[usize]>) {
        if self.variants.enabled()
            && uniforms.len() == self.program.uniform_words()
            && let Some(mask) = outcomes(self.program.uniform_guards(), uniforms)
            && let Some(entry) = self.variants.0.get(usize::from(mask))
            && let Some(variant) = entry.get_or_init(|| self.specialize(mask).map(Box::new))
        {
            if variant.words.iter().enumerate().all(|(i, &src)| src >= i) {
                for (i, &src) in variant.words.iter().enumerate() {
                    uniforms[i] = uniforms[src];
                }
                uniforms.truncate(variant.words.len());
            } else {
                *uniforms = variant.words.iter().map(|&src| uniforms[src]).collect();
            }
            let remap = (variant.samplers.len() != self.program.sampler_count()
                || !variant
                    .samplers
                    .iter()
                    .copied()
                    .eq(0..variant.samplers.len()))
            .then_some(variant.samplers.as_slice());
            return (&variant.program, remap);
        }
        (&self.program, None)
    }

    /// Like [`Self::select_fragment`], operating in place on a uniform slice
    /// without reallocating and returning the active word count.
    pub fn select_fragment_in_place(
        &self,
        uniforms: &mut [f32],
    ) -> (&Program, Option<&[usize]>, usize) {
        let len = uniforms.len();
        if self.variants.enabled()
            && len == self.program.uniform_words()
            && let Some(mask) = outcomes(self.program.uniform_guards(), uniforms)
            && let Some(entry) = self.variants.0.get(usize::from(mask))
            && let Some(variant) = entry.get_or_init(|| self.specialize(mask).map(Box::new))
            && variant.words.len() <= len
        {
            if variant.words.iter().enumerate().all(|(i, &src)| src >= i) {
                for (i, &src) in variant.words.iter().enumerate() {
                    uniforms[i] = uniforms[src];
                }
            } else if variant.words.len() <= 16 {
                let mut tmp = [0.0f32; 16];
                for (i, &src) in variant.words.iter().enumerate() {
                    tmp[i] = uniforms[src];
                }
                uniforms[..variant.words.len()].copy_from_slice(&tmp[..variant.words.len()]);
            } else {
                let remapped: Vec<f32> = variant.words.iter().map(|&src| uniforms[src]).collect();
                uniforms[..remapped.len()].copy_from_slice(&remapped);
            }
            let remap = (variant.samplers.len() != self.program.sampler_count()
                || !variant
                    .samplers
                    .iter()
                    .copied()
                    .eq(0..variant.samplers.len()))
            .then_some(variant.samplers.as_slice());
            return (&variant.program, remap, variant.words.len());
        }
        (&self.program, None, len)
    }

    fn specialize(&self, mask: u8) -> Option<Variant> {
        use super::super::general::compile_translated;
        let base = &self.program;
        let mut vs = compile_translated(Stage::Vertex, &self.vertex_glsl).ok()?;
        let mut fs = compile_translated(Stage::Fragment, &self.fragment_glsl).ok()?;
        vs.enable_fast_opt();
        fs.enable_fast_opt();
        fs.set_guard_outcomes(base.uniform_guards(), mask);
        let program = emit::link_with_indexed_targets(&vs, &fs, 0, &[], 0xff).ok()?;
        // Reuse only the original mesh interpretation and output contract.
        if program.general_attributes() != base.general_attributes()
            || program.position_components() != base.position_components()
            || !program.indexed_targets().eq(base.indexed_targets())
            || program.output_mask() != base.output_mask()
            || !program.blocks().blocks.is_empty()
            || program.fragment_tuples() >= base.fragment_tuples()
        {
            return None;
        }
        let mut words = vec![usize::MAX; program.uniform_words()];
        for u in program.uniforms() {
            let source = base.uniforms().iter().find(|s| s.name == u.name)?;
            if (source.scalar, source.components, source.array_len)
                != (u.scalar, u.components, u.array_len)
            {
                return None;
            }
            for i in 0..usize::from(u.components) * usize::from(u.array_len) {
                *words.get_mut(usize::from(u.word) + i)? = usize::from(source.word) + i;
            }
        }
        if words.iter().any(|&i| i >= base.uniform_words()) {
            return None;
        }
        let mut samplers = Vec::with_capacity(program.sampler_count());
        for i in 0..program.sampler_count() {
            let name = program.sampler_at(i)?;
            let source = (0..base.sampler_count()).find(|&j| {
                base.sampler_at(j) == Some(name) && base.sampler_kind(j) == program.sampler_kind(i)
            })?;
            samplers.push(source);
        }
        Some(Variant {
            program,
            words,
            samplers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphics::compile_general_shader;

    fn guarded() -> SpirvProgram {
        let vertex = "#version 300 es\nlayout(location=0) in vec2 p;out vec2 uv;void main(){uv=p;gl_Position=vec4(p,0.,1.);}";
        let fragment = "#version 300 es\nprecision highp float;in vec2 uv;layout(location=0) out vec4 c;
            uniform highp sampler2D left;uniform highp sampler2D right;
            uniform vec4 mode;uniform vec4 gain;uniform vec4 bias;
            void main(){if(int(mode.x+0.5)==2)c=texture(left,uv)*gain;else c=texture(right,uv)+bias;}";
        let mut vs = compile_general_shader(Stage::Vertex, vertex).unwrap();
        let mut fs = compile_general_shader(Stage::Fragment, fragment).unwrap();
        vs.enable_fast_opt();
        fs.enable_fast_opt();
        let program = emit::link_with_indexed_targets(&vs, &fs, 0, &[], 0xff).unwrap();
        assert_eq!(program.uniform_guards().len(), 1);
        SpirvProgram {
            variants: Variants::new(&program),
            program,
            vertex_glsl: vertex.into(),
            fragment_glsl: fragment.into(),
            samplers: vec![],
            uniform_copies: vec![],
            texture_sizes: vec![],
            buffers: vec![],
            buffer_words: vec![],
            inputs: vec![],
        }
    }

    #[test]
    fn specialization_keeps_active_sampler_identity_and_reloads_each_draws_values() {
        let p = guarded();
        let select = |mode, value| {
            let mut words = vec![value; p.program.uniform_words()];
            words[usize::from(p.program.uniform_guards()[0].word)] = mode;
            let (active, slots) = p.select_fragment(&mut words);
            assert_ne!(active.id(), p.program.id());
            assert!(active.fragment_tuples() < p.program.fragment_tuples());
            assert_eq!(words, [value; 4]);
            assert_eq!(active.uniform_words(), words.len());
            let slots = slots.unwrap();
            assert_eq!(slots.len(), 1);
            assert_eq!(active.sampler_at(0), p.program.sampler_at(slots[0]));
            (active.id(), slots[0])
        };
        let first = select(2.0, 0.25);
        let second = select(1.0, 0.625);
        assert_eq!(first.1, 0);
        assert_eq!(second.1, 1);
        assert_ne!(first.0, second.0);
        assert_eq!(select(2.25, 0.75), first);
        assert_eq!(select(-1.0, 0.875), second);
    }

    #[test]
    fn unsupported_conversions_and_failed_relinks_keep_the_original_resources() {
        let mut p = guarded();
        let lane = usize::from(p.program.uniform_guards()[0].word);
        for bad in [
            f32::NAN,
            f32::INFINITY,
            f32::from_bits(1),
            16777216.,
            -1.0e30,
        ] {
            let mut words = vec![0.; p.program.uniform_words()];
            words[lane] = bad;
            let (active, map) = p.select_fragment(&mut words);
            assert_eq!(active.id(), p.program.id());
            assert!(map.is_none());
            assert_eq!(words.len(), p.program.uniform_words());
            assert_eq!(words[lane].to_bits(), bad.to_bits());
        }
        assert!(p.variants.0.iter().all(|v| v.get().is_none()));
        p.fragment_glsl.clear();
        let mut words = vec![2.; p.program.uniform_words()];
        assert_eq!(p.select_fragment(&mut words).0.id(), p.program.id());
        assert_eq!(p.variants.0.iter().filter(|v| v.get().is_some()).count(), 1);
        assert_eq!(p.select_fragment(&mut Vec::new()).0.id(), p.program.id());
        assert_eq!(words, vec![2.; p.program.uniform_words()]);
    }
}
