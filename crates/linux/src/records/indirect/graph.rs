//! Final JM references for an indirect pair. The consumer is still in its
//! private NOT_STARTED form here. Keep the argument span and the writable
//! portion of the consumer descriptor independent from the full BO extents.
use super::*;

pub(super) fn load(image: &Job, at: usize) -> u64 {
    u64::from_le_bytes(image[at..at + 8].try_into().unwrap())
}
fn address(m: Mapping, off: u64, bytes: u64) -> Address {
    Address::new(m.bo(), off, bytes)
}

pub(super) fn descriptor(
    chain: &mut Chain,
    job: Mapping,
    code: Mapping,
    bytes: u64,
    image: &Job,
) -> io::Result<()> {
    code.executable(0, bytes).map_err(io::Error::other)?;
    let root = address(job, 0, 192);
    let rsd = address(job, 192, 64);
    chain.reference(root, address(job, 320, 256), load(image, 112));
    chain.reference(root, rsd, load(image, 120));
    chain.reference(root, address(job, 256, 32), load(image, 176));
    chain.reference(rsd, address(code, 0, bytes), load(image, 192));
    Ok(())
}

/// Establish the JS1 root and the two exact byte ranges referenced by its
/// push data. AddressSpace::insert reuses an identical BDA mapping. The
/// caller attaches the typed consumer and all of its own data/code edges.
pub(crate) fn helper_chain(
    space: &mut AddressSpace,
    prepared: &v7::Prepared,
    helper: Mapping,
    patch: Mapping,
    args: Mapping,
    arg_offset: u64,
    consumer: Mapping,
) -> io::Result<Chain> {
    let image = prepared.helper();
    let refs = prepared
        .validate(
            image,
            prepared.consumer(),
            v7::kernel().map_err(io::Error::other)?.code(),
        )
        .map_err(io::Error::other)?;
    if refs.addresses.helper != helper.gpu_va
        || refs.addresses.consumer != consumer.gpu_va
        || refs.addresses.helper_code != patch.gpu_va
        || args.gpu_va.checked_add(arg_offset) != Some(refs.addresses.arguments)
    {
        return Err(invalid("stale helper job or arguments"));
    }
    HelperGraph {
        helper,
        patch,
        args,
        arg_offset,
        consumer,
    }
    .chain(space, image, refs.helper_code_bytes)
}

/// The one- and two-dimensional JS1 argument readers have different
/// kernels. Both reference the same argument span and JM patch window.
/// Call only after validating the corresponding typed helper and consumer.
#[derive(Clone, Copy)]
pub(crate) struct HelperGraph {
    pub helper: Mapping,
    pub patch: Mapping,
    pub args: Mapping,
    pub arg_offset: u64,
    pub consumer: Mapping,
}

impl HelperGraph {
    pub(crate) fn chain(
        self,
        space: &mut AddressSpace,
        image: &Job,
        code_bytes: u64,
    ) -> io::Result<Chain> {
        let Self {
            helper,
            patch,
            args,
            arg_offset,
            consumer,
        } = self;
        if !arg_offset.is_multiple_of(4)
            || arg_offset
                .checked_add(ARGUMENT_BYTES)
                .is_none_or(|end| end > args.size)
            || helper.size < COMPUTE_BYTES as u64
            || consumer.size < COMPUTE_BYTES as u64
        {
            return Err(invalid("invalid indirect helper resources"));
        }
        let maps = [args, helper, patch, consumer];
        for (i, &m) in maps.iter().enumerate() {
            if m.generation == 0
                || i != 0 && m.bda
                || maps[..i]
                    .iter()
                    .any(|other| other.reservation == m.reservation || other.handle == m.handle)
            {
                return Err(invalid("aliased helper control allocation"));
            }
            space.insert(m).map_err(io::Error::other)?;
        }
        let root = address(helper, 0, 192);
        let mut chain = Chain::new(root);
        chain.reference(root, address(consumer, 0, 192), load(image, 24));
        descriptor(&mut chain, helper, patch, code_bytes, image)?;
        let push = address(helper, 320, 256);
        chain.reference(
            push,
            address(args, arg_offset, ARGUMENT_BYTES),
            load(image, 328),
        );
        chain.reference(
            push,
            address(consumer, PATCH_OFFSET, PATCH_BYTES),
            load(image, 320),
        );
        Ok(chain)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Private {
    pub(super) helper: Mapping,
    pub(super) patch: Mapping,
    pub(super) consumer: Mapping,
    pub(super) shader: Mapping,
    pub(super) sink: Option<Mapping>,
    pub(super) wls: Option<(Mapping, workgroup::Config)>,
}

impl Private {
    pub(super) fn addresses(self, bindings: Bindings, plan: Plan) -> io::Result<v7::Addresses> {
        let (arguments, output) = bindings.addresses(plan.grid())?;
        // Client bindings can share an allocation. Every control BO has
        // its own handle and reservation, including the optional sink and WLS.
        let all = [
            Some(bindings.dest),
            Some(bindings.args),
            Some(self.helper),
            Some(self.patch),
            Some(self.consumer),
            Some(self.shader),
            self.sink,
            self.wls.map(|(m, _)| m),
        ];
        for (index, entry) in all.iter().enumerate().skip(2) {
            let Some(m) = entry else { continue };
            if m.file != bindings.dest.file
                || m.bda
                || m.generation == 0
                || all[..index]
                    .iter()
                    .flatten()
                    .any(|p| m.handle == p.handle || m.reservation == p.reservation)
            {
                return Err(invalid("aliased indirect control storage"));
            }
        }
        if self.helper.size < COMPUTE_BYTES as u64
            || self.consumer.size < COMPUTE_BYTES as u64
            || self.sink.is_some() != (plan.sink_bytes() != 0)
            || self.sink.is_some_and(|m| m.size < plan.sink_bytes())
        {
            return Err(invalid("invalid private indirect storage size"));
        }
        Ok(v7::Addresses {
            arguments,
            output,
            helper: self.helper.gpu_va,
            helper_code: self.patch.gpu_va,
            consumer: self.consumer.gpu_va,
            consumer_code: self.shader.gpu_va,
            sink: self.sink.map_or(0, |m| m.gpu_va),
        })
    }
    pub(super) fn graph(
        self,
        bindings: Bindings,
        plan: Plan,
        kernel: Consumer<'_>,
        prepared: &v7::Prepared,
    ) -> io::Result<(AddressSpace, Chain)> {
        let helper = prepared.helper();
        let consumer = prepared.consumer();
        let patch = v7::kernel().map_err(io::Error::other)?;
        let refs = prepared
            .validate(helper, consumer, patch.code())
            .map_err(io::Error::other)?;
        let atomic = if let Consumer::Atomic(p) = kernel {
            Some(p)
        } else {
            None
        };
        if prepared.atomic_program() != atomic
            || prepared.plan() != plan
            || refs.addresses != self.addresses(bindings, plan)?
            || refs.output_bytes > bindings.range
            || refs.sink_bytes != plan.sink_bytes()
        {
            return Err(invalid("indirect resources changed during preparation"));
        }
        let mut space = AddressSpace::new(bindings.dest.file);
        space.insert(bindings.dest).map_err(io::Error::other)?;
        space.insert(self.shader).map_err(io::Error::other)?;
        let mut chain = helper_chain(
            &mut space,
            prepared,
            self.helper,
            self.patch,
            bindings.args,
            bindings.arg_offset,
            self.consumer,
        )?;
        descriptor(
            &mut chain,
            self.consumer,
            self.shader,
            refs.consumer_code_bytes,
            consumer,
        )?;
        chain.reference(
            address(self.consumer, 320, 256),
            address(bindings.dest, bindings.offset, refs.output_bytes),
            load(consumer, 320),
        );
        match (kernel, self.wls, refs.wls) {
            (Consumer::Standard(_), None, None) => (),
            (Consumer::Atomic(program), None, None) => {
                atomic::validate_indirect(program, bindings, plan, refs, consumer)?;
            }
            (Consumer::Workgroup { .. }, Some((m, config)), Some((va, bytes))) => {
                if !m.gpu_va.is_multiple_of(4096)
                    || va != m.gpu_va
                    || bytes > m.size
                    || bytes != u64::from(config.storage.sizes()[1])
                    || config.storage.grid() != plan.grid()
                    || load(consumer, 260) as u32 != config.control
                {
                    return Err(invalid("invalid indirect WLS extent or control"));
                }
                space.insert(m).map_err(io::Error::other)?;
                chain.reference(
                    address(self.consumer, 256, 32),
                    address(m, 0, bytes),
                    load(consumer, 272),
                );
            }
            _ => return Err(invalid("missing or unexpected indirect WLS reference")),
        }
        if let Some(sink) = self.sink {
            space.insert(sink).map_err(io::Error::other)?;
            if let Consumer::Atomic(_) = kernel {
                // validate_indirect checked both the threshold and the
                // private pointer in the submitted descriptor.
                chain.reference(
                    address(self.consumer, 320, 256),
                    address(sink, 0, refs.sink_bytes),
                    load(consumer, 344),
                );
                return Ok((space, chain));
            }
            let guard = plan
                .guard(sink.gpu_va)
                .map_err(io::Error::other)?
                .ok_or_else(|| invalid("missing indirect guard"))?;
            let (first, boundary) = match kernel {
                Consumer::Standard(k) => k.fields(guard),
                Consumer::Atomic(_) => unreachable!(),
                Consumer::Workgroup { .. } => (0, (bindings.range % 8 >= 4).then_some(4)),
            };
            if refs
                .sink_refs
                .iter()
                .map(|(offset, _)| *offset)
                .ne(std::iter::once(first).chain(boundary))
            {
                return Err(invalid("incomplete indirect protection"));
            }
            for &(off, va) in &refs.sink_refs {
                chain.reference(
                    address(self.shader, 0, refs.consumer_code_bytes),
                    address(sink, off, refs.sink_bytes - off),
                    va,
                );
            }
        }
        Ok((space, chain))
    }
}
