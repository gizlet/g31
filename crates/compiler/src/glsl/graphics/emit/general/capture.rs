//! A second form of a vertex shader, for transform feedback. It stores words in
//! the buffers of the application, and nothing for the tiler.
use super::super::feedback::{CaptureStage, FeedbackOutput, FeedbackProgram, FeedbackVarying};
use super::*;

/// The most words that a vertex can write.
const MAX_WORDS: usize = 64;

/// A word that each vertex writes.
#[derive(Clone, Copy)]
enum Word {
    /// A vector for the next stage, and a lane there.
    Lane(usize, usize),
    Position(usize),
    Size,
}

/// What an application has asked for.
#[derive(Clone)]
pub(in crate::glsl::graphics::emit) struct Request {
    varyings: Vec<FeedbackVarying>,
    /// Those in front of the words of the next vertex in each buffer.
    buffers: Vec<Vec<Word>>,
    interleaved: bool,
}

/// The form of a shader for a request, with what it takes to emit it.
pub(super) struct Form {
    vectors: Vec<PackedVarying>,
    outputs: Vec<FeedbackOutput>,
    pub live: Vec<bool>,
    pub lookups: Vec<bool>,
    uses: Vec<u32>,
}

impl Request {
    pub fn new(vertex: &Shader<'_>, names: &[&str], interleaved: bool) -> Result<Self> {
        let mut request = Self {
            varyings: Vec::with_capacity(names.len()),
            buffers: Vec::new(),
            interleaved,
        };
        for (i, &name) in names.iter().enumerate() {
            if names[..i].contains(&name) {
                return Err(error(1, "one varying for transform feedback twice"));
            }
            let float = blocks::Scalar::Float;
            let (words, shape, size): (Vec<_>, _, _) = match name {
                "gl_Position" => ((0..4).map(Word::Position).collect(), (float, 4, 1), 1),
                "gl_PointSize" if vertex.point_size.is_some() => {
                    (vec![Word::Size], (float, 1, 1), 1)
                }
                _ => {
                    let found = vertex.exchange.find(name);
                    let found = found.ok_or(error(1, "unknown varying for transform feedback"))?;
                    let (first, count) = found.vectors;
                    let vectors = vertex.general_varyings_out[first..][..count].iter();
                    let words = vectors.zip(first..).flat_map(|(varying, at)| {
                        (0..varying.decl.width).map(move |lane| Word::Lane(at, lane))
                    });
                    let ty = found.ty;
                    let shape = (scalar_of(ty.class, 1)?, ty.width / ty.columns, ty.columns);
                    (words.collect(), shape, ty.array.all())
                }
            };
            let (scalar, rows, columns) = shape;
            request.varyings.push(FeedbackVarying {
                name: owned(name)?,
                scalar,
                components: rows as u8,
                columns: columns as u8,
                size: u16::try_from(size).map_err(|_| error(1, "a long varying"))?,
            });
            match request.buffers.last_mut().filter(|_| interleaved) {
                Some(buffer) => buffer.extend(words),
                None => request.buffers.push(words),
            }
        }
        let most = if interleaved { MAX_WORDS } else { 4 };
        if request.buffers.len() > 4 || request.buffers.iter().any(|b| b.len() > most) {
            return Err(error(1, "too many words for transform feedback"));
        }
        Ok(request)
    }

    /// `vertex` is the shader of the request, maybe after optimization.
    pub(super) fn form(&self, vertex: &Shader<'_>) -> Result<Form> {
        let node = |word: Word| match word {
            Word::Lane(vector, lane) => {
                let value = vertex.general_varyings_out[vector].value.clone();
                value.map(|v| v.idx[lane])
            }
            Word::Position(lane) => Some(vertex.main.idx[lane]),
            Word::Size => vertex.point_size,
        };
        let (mut vectors, mut outputs) = (Vec::new(), Vec::new());
        for (buffer, words) in self.buffers.iter().enumerate() {
            for (k, words) in words.chunks(4).enumerate() {
                let lanes: Option<Vec<_>> = words.iter().map(|&word| node(word)).collect();
                let lanes = lanes.ok_or(error(1, "captured varying was never assigned"))?;
                outputs.push(FeedbackOutput {
                    name: String::new(),
                    components: lanes.len() as u8,
                    buffer: buffer as u8,
                    offset: 16 * k as u32,
                });
                vectors.push(PackedVarying::words(lanes));
            }
        }
        let (live, lookups, uses) = mark_general_live_roots(vertex, false, &vectors, false);
        Ok(Form {
            vectors,
            outputs,
            live,
            lookups,
            uses,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit(
        self,
        form: Form,
        vertex: &Shader<'_>,
        plan: StageUniformPlan,
        ubo_linked_word: Vec<u16>,
        attributes: &[Option<u8>],
        lookup_unit: &[Option<u8>],
        colors: Slots,
        words: usize,
    ) -> Result<FeedbackProgram> {
        let mut code = Vec::new();
        let exports = Exports {
            vectors: &form.vectors,
            drawn: false,
        };
        let built = build_general_stage(
            vertex,
            plan,
            ubo_linked_word,
            exports,
            &[],
            [false; MAX_VARYINGS],
            attributes,
            lookup_unit,
            form.live,
            form.uses,
            colors,
            &mut code,
        )?;
        let stride = |buffer: &Vec<Word>| 4 * buffer.len() as u32;
        Ok(FeedbackProgram {
            code,
            push: built.push,
            words,
            outputs: form.outputs,
            varyings: self.varyings,
            strides: self.buffers.iter().map(stride).collect(),
            interleaved: self.interleaved,
            stage: Some(CaptureStage {
                wide_registers: built.wide_regs,
                private_bytes: built.private_bytes,
                samples: form.lookups.contains(&true),
            }),
        })
    }
}
