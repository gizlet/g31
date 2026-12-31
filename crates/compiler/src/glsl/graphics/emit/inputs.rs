//! Resolve block reads after raster and transform feedback have both
//! allocated their ordinary uniforms. Slot order stays independent of draw
//! state. Each hardware program still has its own compact push table.
use super::{Alu, Emitter, Op, Program, Push, Result, Shader, Stage, blocks, error};
use std::sync::Arc;

impl Emitter<'_> {
    /// The raw coordinate is in r8. No other value lives in r9 until
    /// the following bounds check computes the safe texel address.
    pub(super) fn flat_index(&mut self) -> Result<Op> {
        let word = self
            .slots
            .iter()
            .position(|p| *p == Push::FlatInteger)
            .ok_or(error(1, "unbound flat integer coordinate"))? as u8;
        let first = Op::Push { dst: 8, word };
        let Some((instance, stride)) =
            self.slots.iter().enumerate().find_map(|(slot, p)| match p {
                Push::FlatInstance(k) => Some((slot, *k)),
                _ => None,
            })
        else {
            return Ok(first);
        };
        self.emit(first)?;
        self.emit(Op::Push {
            dst: 9,
            word: instance as u8,
        })?;
        // All four coordinate staging registers are free before the load.
        // r10 carries the original integer literal, never a rounded f32.
        match stride {
            1 => {}
            2 => self.emit(Op::Arithmetic {
                dst: 9,
                op: Alu::Add(9, 9),
            })?,
            k => {
                let scale = self.literal(10, k, 1)?;
                self.emit(scale)?;
                self.emit(Op::Arithmetic {
                    dst: 9,
                    op: Alu::Mul(9, 10),
                })?;
            }
        }
        Ok(Op::Arithmetic {
            dst: 8,
            op: Alu::Add(8, 9),
        })
    }

    /// The index stays in integer registers. Starting at zero, select
    /// the current candidate on equality then decrement the residual.
    /// An unmatched index never accesses data outside the table.
    pub(super) fn table(&mut self, node: usize, dst: u8, free: u16, line: usize) -> Result<Op> {
        let n = self
            .shader
            .tables
            .binary_search_by_key(&node, |t| t.output)
            .map_err(|_| error(line, "missing uniform table"))?;
        let table = &self.shader.tables[n];
        if free.count_ones() < 1 + u32::from(table.candidates.len() > 1) {
            return Err(error(line, "uniform table register pressure"));
        }
        let index = free.trailing_zeros() as u8;
        let one = (free & (free - 1)).trailing_zeros() as u8;
        self.emit(Op::Push {
            dst: index,
            word: self.block_word(table.index, line)?,
        })?;
        if table.candidates.len() > 1 {
            // Raw i32 one. A floating-point 1.0 would step by 0x3f800000.
            let literal = self.literal(one, 1, line)?;
            self.emit(literal)?;
        }
        for (i, &candidate) in table.candidates.iter().enumerate() {
            let select = Op::SelectWord {
                dst,
                index,
                word: self.block_word(candidate, line)?,
                first: i == 0,
            };
            if i + 1 == table.candidates.len() {
                return Ok(select);
            }
            self.emit(select)?;
            self.emit(Op::Arithmetic {
                dst: index,
                op: Alu::Sub(index, one),
            })?;
        }
        Err(error(line, "empty uniform table"))
    }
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
        // The feedback pass can discover additional vertex uniforms.
        // Reserve the private reference after those, without moving any
        // externally visible location or changing the block tail order.
        if fragment.is_some_and(|f| f.alpha_test.is_some()) {
            let reference = self
                .fragment_push
                .iter_mut()
                .find(|v| **v == Push::AlphaReference)
                .ok_or(error(1, "missing alpha reference"))?;
            if self.words >= 112 {
                return Err(error(1, "linked uniform limit"));
            }
            *reference = Push::Uniform(self.words as u16);
            self.words += 1;
        }
        if self.is_general() {
            return Ok(self);
        }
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
                Stage::Compute => false,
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
                    *input = Push::Uniform((base + word) as u16);
                }
            }
            Ok(())
        };
        resolve(&mut self.vertex_push, &offsets[0])?;
        resolve(before_expansion, &offsets[0])?;
        resolve(&mut self.fragment_push, &offsets[1])?;
        self.refresh_push_flags();
        if let Some(f) = self.capture.as_mut() {
            f.words = self.words;
            resolve(&mut f.push, &offsets[0])?;
        }
        self.blocks = Arc::new(interface);
        Ok(self)
    }
}
