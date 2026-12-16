//! Resolve block reads after raster and transform feedback have both
//! allocated their ordinary uniforms. Slot order stays independent of draw
//! state. Each hardware program still has its own compact push table.
use super::{Emitter, Program, Push, Result, Shader, Stage, blocks, error};
use std::sync::Arc;

impl Emitter<'_> {
    pub(super) fn block_word(&self, node: usize, line: usize) -> Result<u8> {
        let missing = error(line, "unbound uniform block input");
        let index = self
            .shader
            .block_nodes
            .binary_search(&node)
            .map_err(|_| missing)?;
        let slot = self
            .slots
            .iter()
            .position(|p| *p == Push::Block(index))
            .ok_or(missing)?;
        Ok(slot as u8)
    }
}

impl Program {
    pub(super) fn bind_blocks(
        self,
        vertex: &Shader<'_>,
        fragment: Option<&Shader<'_>>,
    ) -> Result<Self> {
        self.bind_with_capture(vertex, fragment, &mut [])
    }

    pub(super) fn bind_with_capture(
        mut self,
        vertex: &Shader<'_>,
        fragment: Option<&Shader<'_>>,
        before_expansion: &mut [Push],
    ) -> Result<Self> {
        if !vertex.blocks.has_blocks() && fragment.is_none_or(|f| !f.blocks.has_blocks()) {
            if let Some(f) = self.capture.as_mut() {
                f.words = self.words;
            }
            return Ok(self);
        }
        let empty = blocks::Declarations::new(Stage::Fragment, vertex.language, 0);
        let mut interface =
            blocks::Interface::link(&vertex.blocks, fragment.map_or(&empty, |f| &f.blocks))?;
        let captured = self.capture.as_ref().map_or(&[][..], |f| &f.push);
        let offsets = interface.compact(|stage, index| {
            let needle = Push::Block(index);
            match stage {
                Stage::Vertex => {
                    self.vertex_push.contains(&needle)
                        || captured.contains(&needle)
                        || before_expansion.contains(&needle)
                }
                Stage::Fragment => self.fragment_push.contains(&needle),
            }
        });
        let base = self.words;
        self.words += interface.words.len();
        if self.words > 112 {
            return Err(error(1, "linked uniform limit"));
        }
        let resolve = |push: &mut [Push], slots: &[Option<usize>]| -> Result<()> {
            for input in push {
                if let Push::Block(index) = *input {
                    let word = slots
                        .get(index)
                        .copied()
                        .flatten()
                        .ok_or(error(1, "invalid uniform block slot"))?;
                    *input = Push::Uniform((base + word) as u8);
                }
            }
            Ok(())
        };
        resolve(&mut self.vertex_push, &offsets[0])?;
        resolve(before_expansion, &offsets[0])?;
        resolve(&mut self.fragment_push, &offsets[1])?;
        if let Some(f) = self.capture.as_mut() {
            f.words = self.words;
            resolve(&mut f.push, &offsets[0])?;
        }
        self.blocks = Arc::new(interface);
        Ok(self)
    }
}
