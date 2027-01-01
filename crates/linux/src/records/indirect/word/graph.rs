use super::super::graph::{descriptor, load};
use super::*;
use g31_bifrost::word::{IMAGE_OFFSET, OUTPUT_OFFSET};

#[derive(Clone, Copy)]
pub(super) struct Window {
    pub bo: Mapping,
    pub offset: u64,
    pub range: u64,
}
impl Window {
    pub fn va(self) -> io::Result<u64> {
        let base = self
            .bo
            .gpu_va
            .checked_add(self.offset)
            .ok_or_else(|| invalid("image word address overflow"))?;
        if !self.offset.is_multiple_of(4)
            || !base.is_multiple_of(4)
            || self
                .offset
                .checked_add(self.range)
                .is_none_or(|end| end > self.bo.size)
            || base.checked_add(self.range).is_none_or(|end| end > 1 << 32)
        {
            return Err(invalid("invalid image word window"));
        }
        Ok(base)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Grid {
    Direct(Dispatch1D),
    Indirect(Plan, Window),
}

#[derive(Clone, Copy)]
pub(super) struct Launch {
    pub program: ImageWord,
    pub grid: Grid,
    pub image: Option<Window>,
    pub output: Option<Window>,
}

#[derive(Clone, Copy)]
pub(super) struct Control {
    pub job: Mapping,
    pub code: Mapping,
}
pub(super) struct Pair<'a> {
    pub helper: Control,
    pub prepared: &'a v7::Prepared,
}

impl Launch {
    pub fn code(self) -> io::Result<Vec<u8>> {
        match self.grid {
            Grid::Direct(_) => Ok(self.program.code(self.image.is_some())),
            Grid::Indirect(p, _) => p
                .word_code(self.program, self.image.is_some())
                .map_err(io::Error::other),
        }
    }

    // The complete command window and actual largest legal return span
    // differ when there is a partial final group in the result storage.
    pub fn extent(self) -> io::Result<u64> {
        let returns = self.program.return_values();
        let range = self.output.map_or(0, |w| w.range);
        let bytes = match self.grid {
            Grid::Direct(grid) => {
                if returns {
                    grid.output_bytes()
                } else {
                    0
                }
            }
            Grid::Indirect(plan, args) => {
                let (groups, local) = plan.grid().dimensions();
                let stride = 4 * u64::from(local);
                let limit = if returns {
                    (range / stride).min(65535)
                } else {
                    65535
                };
                let extent = if returns { limit * stride } else { 0 };
                if args.range != ARGUMENT_BYTES
                    || u64::from(groups) != limit.max(1)
                    || plan != Plan::word(local, range, returns).map_err(io::Error::other)?
                    || plan.word_output_bytes().map_err(io::Error::other)? != extent
                    || limit == 0 && self.image.is_some()
                {
                    return Err(invalid("incorrect indirect image word bounds"));
                }
                extent
            }
        };
        if bytes > range
            || self.output.is_some() != (bytes != 0)
            || self.image.is_some_and(|w| w.range != 4)
        {
            return Err(invalid("incomplete image word binding"));
        }
        Ok(bytes)
    }

    pub fn image(self) -> io::Result<Option<u64>> {
        self.image.map(Window::va).transpose()
    }
    fn output(self) -> io::Result<u64> {
        self.output
            .map(Window::va)
            .transpose()
            .map(Option::unwrap_or_default)
    }

    pub fn direct(self, m: Control) -> io::Result<Job> {
        let Grid::Direct(grid) = self.grid else {
            return Err(invalid("expected direct image word job"));
        };
        self.program
            .job(
                m.job.gpu_va,
                m.code.gpu_va,
                grid,
                self.output()?,
                self.image()?,
            )
            .map_err(io::Error::other)
    }
    pub fn addresses(self, m: Control, helper: Control) -> io::Result<v7::Addresses> {
        let Grid::Indirect(_, args) = self.grid else {
            return Err(invalid("unexpected image helper"));
        };
        Ok(v7::Addresses {
            helper: helper.job.gpu_va,
            helper_code: helper.code.gpu_va,
            consumer: m.job.gpu_va,
            consumer_code: m.code.gpu_va,
            arguments: args.va()?,
            output: self.output()?,
            sink: 0,
        })
    }

    pub fn graph(
        self,
        m: Control,
        job: &Job,
        code: &[u8],
        pair: Option<Pair<'_>>,
    ) -> io::Result<(AddressSpace, Chain)> {
        let bytes = self.extent()?;
        if code != self.code()? || m.job.size < COMPUTE_BYTES as u64 || m.job.bda || m.code.bda {
            return Err(invalid("invalid image word control storage"));
        }
        let mut space = AddressSpace::new(m.job.file);
        let args = match self.grid {
            Grid::Indirect(_, a) => Some(a.bo),
            _ => None,
        };
        let roles = [
            Some(m.job),
            Some(m.code),
            self.output.map(|w| w.bo),
            self.image.map(|w| w.bo),
            args,
            pair.as_ref().map(|p| p.helper.job),
            pair.as_ref().map(|p| p.helper.code),
        ];
        for (i, role) in roles.iter().enumerate() {
            let Some(bo) = role else { continue };
            if bo.generation == 0
                || roles[..i]
                    .iter()
                    .flatten()
                    .any(|b| b.handle == bo.handle || b.reservation == bo.reservation)
            {
                return Err(invalid("aliased image word allocation"));
            }
            space.insert(*bo).map_err(io::Error::other)?;
        }
        let mut chain = match (self.grid, pair) {
            (Grid::Direct(_), None) => {
                if job != &self.direct(m)? {
                    return Err(invalid("modified direct image word job"));
                }
                Chain::new(Address::new(m.job.bo(), 0, 192))
            }
            (Grid::Indirect(plan, args), Some(Pair { helper, prepared })) => {
                let patch = v7::kernel().map_err(io::Error::other)?.code();
                let refs = prepared
                    .validate(prepared.helper(), job, patch)
                    .map_err(io::Error::other)?;
                if prepared.plan() != plan
                    || prepared.word_program() != Some((self.program, self.image()?))
                    || refs.addresses != self.addresses(m, helper)?
                    || refs.consumer_code_bytes != code.len() as u64
                    || refs.output_bytes != bytes
                    || refs.sink_bytes != 0
                    || refs.wls.is_some()
                    || !refs.sink_refs.is_empty()
                {
                    return Err(invalid("stale image word pair"));
                }
                helper_chain(
                    &mut space,
                    prepared,
                    helper.job,
                    helper.code,
                    args.bo,
                    args.offset,
                    m.job,
                )?
            }
            _ => return Err(invalid("missing or unexpected image word helper")),
        };
        descriptor(&mut chain, m.job, m.code, code.len() as u64, job)?;
        let push = Address::new(m.job.bo(), 320, 256);
        for (binding, at, len) in [
            (self.output, OUTPUT_OFFSET, bytes),
            (self.image, IMAGE_OFFSET, 4),
        ] {
            let va = load(job, at);
            if let Some(w) = binding {
                if w.va()? != va {
                    return Err(invalid("unexpected image word address"));
                }
                chain.reference(push, Address::new(w.bo.bo(), w.offset, len), va);
            } else if va != 0 {
                return Err(invalid("unbound image word reference"));
            }
        }
        Ok((space, chain))
    }
}
