//! Indirect word-image operations must not clip the number of atomics
//! to the size of the source image, even for a single bound texel.
use super::*;
use crate::word::Program;
impl Plan {
    pub fn word(local: u32, range: u64, return_values: bool) -> Result<Self, Error> {
        Dispatch1D::new(1, local)?;
        if range > u64::from(u32::MAX) || (!return_values && range != 0) {
            return Err(Error::InvalidExtent);
        }
        let limit = if return_values {
            (range / (4 * u64::from(local))).min(u64::from(GROUP_MAX)) as u32
        } else {
            GROUP_MAX
        };
        Ok(Self {
            kind: Kind::Word(return_values),
            grid: Dispatch1D::new(limit.max(1), local)?,
            limit,
            stride: 0,
            range: if limit == 0 { 0 } else { range },
            guarded: false,
            empty_y_limit: GROUP_MAX,
        })
    }
    pub fn word_output_bytes(self) -> Result<u64, Error> {
        match self.kind {
            Kind::Word(returns) => Ok(if returns && self.limit != 0 {
                self.grid.output_bytes()
            } else {
                0
            }),
            _ => Err(Error::InvalidJob),
        }
    }
    pub fn word_code(self, program: Program, bound: bool) -> Result<Vec<u8>, Error> {
        if self.kind != Kind::Word(program.return_values()) {
            return Err(Error::InvalidJob);
        }
        program.validate()?;
        if self.limit == 0 {
            if bound {
                return Err(Error::InvalidAddress);
            }
            Ok(crate::word::quiet())
        } else {
            Ok(program.code(bound))
        }
    }
    pub fn prepare_word(
        self,
        a: Addresses,
        program: Program,
        image: Option<u64>,
        code: &[u8],
    ) -> Result<Prepared, Error> {
        if a.sink != 0 || code != self.word_code(program, image.is_some())? {
            return Err(Error::InvalidJob);
        }
        let consumer = program.template(
            a.consumer,
            a.consumer_code,
            self.grid,
            a.output,
            image,
            self.limit == 0,
        )?;
        let refs = References {
            addresses: a,
            helper_code_bytes: kernel()?.code().len() as u64,
            consumer_code_bytes: code.len() as u64,
            output_bytes: self.word_output_bytes()?,
            sink_bytes: 0,
            wls: None,
            sink_refs: Vec::new(),
        };
        // arm validates the complete output window and all control
        // spans. The image texel is a separate read or read/write root.
        let mut prepared = self.arm(consumer, refs)?;
        if let Some(va) = image {
            let limit = end(va, 4, 4)?;
            for (base, len) in [
                (a.helper, COMPUTE_BYTES as u64),
                (a.helper_code, prepared.refs.helper_code_bytes),
                (a.arguments, ARGUMENT_BYTES),
                (a.output, self.range),
            ] {
                if base < limit && va < base + len {
                    return Err(Error::Overlap);
                }
            }
        }
        prepared.word_program = Some((program, image));
        Ok(prepared)
    }
}
