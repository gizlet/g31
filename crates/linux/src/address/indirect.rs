//! Indirect work with physical storage pointers keeps both the argument BO
//! and the device-address closure. The host bounds the template from
//! allocation extents. The GPU is the sole reader of dispatch dimensions.
use super::*;
use crate::records::indirect::{completion, helper_chain};
use g31_bifrost::indirect as v7;

pub(super) struct Patch<'a> {
    pub expected: v7::Plan,
    pub helper: Mapping,
    pub patch: Mapping,
    pub args: Mapping,
    pub offset: u64,
    pub prepared: &'a v7::Prepared,
}

impl Patch<'_> {
    pub(super) fn attach(
        &self,
        space: &mut AddressSpace,
        job: Mapping,
        code: Mapping,
        template: &v7::Job,
        shader: &[u8],
        output_bytes: u64,
    ) -> io::Result<Chain> {
        let image = self.prepared.consumer();
        let refs = self
            .prepared
            .validate(
                self.prepared.helper(),
                image,
                v7::kernel().map_err(io::Error::other)?.code(),
            )
            .map_err(io::Error::other)?;
        if self.prepared.plan() != self.expected
            || refs.output_bytes != output_bytes
            || refs.addresses.consumer_code != code.gpu_va
            || refs.consumer_code_bytes != shader.len() as u64
            || refs.addresses.output != wide(template, 320)
            || refs.sink_bytes != 0
            || template[..16] != image[..16]
            || template[40..] != image[40..]
        {
            return Err(invalid("foreign address program or patch"));
        }
        helper_chain(
            space,
            self.prepared,
            self.helper,
            self.patch,
            self.args,
            self.offset,
            job,
        )
    }
}

impl Device {
    /// The limit comes from current Vulkan bindings. It may be zero if
    /// only a no-op can be valid. The helper still validates all three
    /// dimensions on the GPU and reports any nonempty command as an error.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_address_indirect(
        &self,
        op: Op,
        local: u32,
        limit: u32,
        push: &[u8],
        buffers: &[&Buffer],
        args: &Buffer,
        offset: u64,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        if limit > 65535
            || op == Op::Publish && (limit > 1 || local != 1)
            || push.len() != op.push_bytes()
            || buffers.len() > MAX_ADDRESS_BUFFERS
            || args.file_id() != self.id()
            || !args.address_data()
            || !offset.is_multiple_of(4)
            || offset.checked_add(12).is_none_or(|n| n > args.size())
        {
            return Err(invalid("invalid physical-storage indirect command"));
        }
        if !deps.is_empty() {
            submit::dependencies(self.id(), deps)?;
        }
        // A zero-size launch never accesses application pointers. Keep a
        // structurally valid private consumer, even for unbound addresses.
        if limit == 0 {
            return self.empty_address(local, args, offset, deps);
        }
        self.arm_address(op, local, limit, push, buffers, args, offset, deps)
    }
    fn empty_address(
        &self,
        local: u32,
        args: &Buffer,
        offset: u64,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        let grid = Dispatch1D::new(1, local).map_err(io::Error::other)?;
        let sink = self.allocate(grid.output_bytes() as u32, MemoryKind::Data)?;
        let mut words = [0u8; 24];
        for pair in words[..16].as_chunks_mut::<8>().0 {
            *pair = sink.gpu_va().to_le_bytes();
        }
        self.arm_address(Op::Direct, local, 0, &words, &[&sink], args, offset, deps)
    }

    #[allow(clippy::too_many_arguments)]
    fn arm_address(
        &self,
        op: Op,
        local: u32,
        limit: u32,
        push: &[u8],
        buffers: &[&Buffer],
        args: &Buffer,
        offset: u64,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        let shape = v7::Plan::address(local, limit).map_err(io::Error::other)?;
        let mut maps = Vec::new();
        maps.try_reserve_exact(buffers.len())
            .map_err(io::Error::other)?;
        {
            let registry = self
                .0
                .buffers
                .lock()
                .map_err(|_| io::Error::other("poisoned GEM table"))?;
            for &b in buffers {
                maps.push(self.address_mapping(b, &registry)?);
            }
        }
        let plan = Plan::new(self.id(), op, shape.grid(), push, &maps)?;
        // Keep the direct source read-only. Publishing pointer values
        // does not write the allocations those pointers name. Only a GPU
        // table load requires the entire possible writer closure.
        let mut writers = Vec::new();
        let usage = match plan.access.usage(buffers, &mut writers)? {
            ImageUse::Transfer(dst, src) => ImageUse::AddressTransfer(dst, src, args),
            ImageUse::Address(closure) => ImageUse::AddressWithReader(closure, args),
            _ => return Err(invalid("invalid address launch usage")),
        };
        let mut bos = Vec::new();
        bos.try_reserve_exact(buffers.len() + 5)
            .map_err(io::Error::other)?;
        let args_map = maps
            .iter()
            .find(|m| m.handle == args.handle())
            .copied()
            .unwrap_or_else(|| args.mapping());
        let program = op.code();
        let helper_code = v7::kernel().map_err(io::Error::other)?.code();
        let helper = self.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let consumer = self.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let patch = self.allocate(helper_code.len() as u32, MemoryKind::Code)?;
        let shader = self.allocate(program.len() as u32, MemoryKind::Code)?;
        let a = v7::Addresses {
            arguments: args
                .gpu_va()
                .checked_add(offset)
                .ok_or_else(|| invalid("argument offset overflow"))?,
            output: wide(push, 0),
            sink: 0,
            helper: helper.gpu_va(),
            consumer: consumer.gpu_va(),
            helper_code: patch.gpu_va(),
            consumer_code: shader.gpu_va(),
        };
        let direct = shape
            .address_template(a, op, push)
            .map_err(io::Error::other)?;
        let prepared = shape
            .prepare_address(a, op, push, &direct, &program)
            .map_err(io::Error::other)?;
        let pair = Patch {
            expected: shape,
            helper: helper.mapping(),
            patch: patch.mapping(),
            args: args_map,
            offset,
            prepared: &prepared,
        };
        let (space, chain) = plan.graph_with(
            consumer.mapping(),
            shader.mapping(),
            &program,
            &direct,
            Some(pair),
        )?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        bos.extend_from_slice(buffers);
        if !buffers.iter().any(|b| b.handle() == args.handle()) {
            bos.push(args);
        }
        bos.extend([&helper, &consumer, &patch, &shader]);
        helper.write(0, prepared.helper())?;
        consumer.write(0, prepared.consumer())?;
        patch.write(0, helper_code)?;
        shader.write(0, &program)?;
        let check = completion(self, prepared, &helper, &consumer);
        self.submit_checked(
            &checked,
            &bos,
            deps,
            Stage::VertexTiler,
            usage,
            None,
            Some(check),
        )
    }
}
