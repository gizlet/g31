//! Patch size is context state. Cache only linked, immutable code and
//! specialize the table for the number of input vertices at draw time.
use super::*;
use g31_compiler::{
    glsl::{
        geometry::Shader as Gs,
        tessellation::{Control, Domain, Evaluation, Spacing},
    },
    tessellation::Pipeline,
};

pub(in crate::gl) struct Patches {
    pub control: Arc<Control>,
    pub evaluation: Arc<Evaluation>,
    cache: Mutex<Vec<Arc<Pipeline>>>,
}
impl Patches {
    pub(super) fn link(
        control: Arc<Control>,
        evaluation: Arc<Evaluation>,
        gs: Option<&Gs>,
    ) -> std::result::Result<Self, String> {
        // Check the complete interface before exposing a successful
        // link. The actual input array length can change after linking.
        let base = Pipeline::new(&control, &evaluation, gs, 32, 1)
            .map_err(|e| format!("invalid patch pipeline: {e}"))?;
        Ok(Self {
            control,
            evaluation,
            cache: Mutex::new(vec![Arc::new(base)]),
        })
    }
    pub fn specialize(&self, gs: Option<&Gs>, vertices: u32) -> Result<Arc<Pipeline>> {
        if let Some(x) = lock(&self.cache)
            .iter()
            .find(|p| p.input_vertices() == vertices)
        {
            return Ok(x.clone());
        }
        let p = Arc::new(
            Pipeline::new(&self.control, &self.evaluation, gs, vertices, 1)
                .map_err(|_| INVALID_OPERATION)?,
        );
        let mut cache = lock(&self.cache);
        if let Some(cached) = cache.iter().find(|c| c.input_vertices() == vertices) {
            return Ok(cached.clone());
        }
        if cache.len() >= 4 {
            cache.remove(0);
        }
        cache.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        cache.push(p.clone());
        Ok(p)
    }
    pub fn parameter(&self, key: u32) -> Result<i32> {
        let mode = self.evaluation.mode;
        Ok(match key {
            0x8e75 => self.control.vertices as i32,
            0x8e76 => match mode.domain {
                Domain::Triangles => 4,
                Domain::Quads => 7,
                Domain::Isolines => 0x8e7a,
            },
            0x8e77 => match mode.spacing {
                Spacing::Equal => 0x202,
                Spacing::Odd => 0x8e7b,
                Spacing::Even => 0x8e7c,
            },
            0x8e78 => {
                if mode.clockwise {
                    0x900
                } else {
                    0x901
                }
            }
            0x8e79 => i32::from(mode.points),
            _ => return Err(INVALID_OPERATION),
        })
    }
}
