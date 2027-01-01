//! Private, explicitly ordered capture -> compute hand-off. Every launch
//! has its own TLS arena, even when several packets use the same kernel.
use super::{Buffer, Device, Fence, Kernel, Layout, MemoryKind, invalid, io};
use crate::{DeviceInfo, Stage, probe, submit::ImageUse};
use g31_bifrost::{JobHeader, JobType, isa::PREFETCH_PADDING, polygon::Launch};
use g31_compiler::COMPUTE_BYTES;
use g31_execution::{Address, AddressSpace, Chain, Mapping};

pub(in crate::triangle) struct Plan<'a> {
    kernel: &'a Kernel,
    groups: u32,
    uniforms: &'a [f32],
    present: u64,
    threads: u32,
    pub(in crate::triangle) input_bytes: u32,
    pub(in crate::triangle) output_bytes: u32,
    offsets: [u32; 2],
    tls_bytes: u32,
}

#[derive(Debug, Clone, Copy)]
struct Storage {
    job: Mapping,
    code: Mapping,
    raw: Mapping,
    output: Mapping,
    tls: Option<Mapping>,
    counter: Option<Mapping>,
}

impl<'a> Plan<'a> {
    pub(super) fn new(
        kernel: &'a Kernel,
        layout: Layout,
        groups: u32,
        uniforms: &'a [f32],
        device: &DeviceInfo,
    ) -> io::Result<Self> {
        if layout.varyings > 2
            || layout.flat_mask >> layout.varyings != 0
            || kernel.groups_per_record() != 1
            || kernel.input_stride() != 3 * layout.raw_stride()
            || kernel.output_stride() != layout.vertex_count() * layout.raster_stride()
            || kernel.local() != layout.slots()
        {
            return Err(invalid("incompatible polygon clip kernel"));
        }
        Self::compute(kernel, groups, uniforms, device, [0; 2])
    }

    /// Each offset denotes the start of a logical array. A tessellation
    /// control record can feed multiple physical workgroups. Gathering is
    /// always bounded by the logical array, independently of output shape.
    pub(in crate::triangle) fn compute(
        kernel: &'a Kernel,
        groups: u32,
        uniforms: &'a [f32],
        device: &DeviceInfo,
        offsets: [u32; 2],
    ) -> io::Result<Self> {
        let threads = u32::try_from(if device.thread_tls_alloc == 0 {
            device.max_threads
        } else {
            device.thread_tls_alloc
        })
        .map_err(io::Error::other)?;
        let present = device.shader_present;
        let [tls_bytes, wls] = kernel
            .scratch(present, threads)
            .map_err(io::Error::other)?
            .sizes();
        let code = kernel.code();
        let scalars = uniforms.len()
            + usize::from(kernel.gathers_records())
            + usize::from(kernel.gathers_words());
        let words = if kernel.uses_counter() {
            scalars.next_multiple_of(2) + 2
        } else {
            scalars
        };
        if !(1..=65535).contains(&groups)
            || !(1..=64).contains(&kernel.local())
            || offsets.into_iter().any(|offset| !offset.is_multiple_of(16))
            || kernel.push_words() > g31_bifrost::polygon::MAX_UNIFORMS
            || kernel.push_words() != words
            || kernel.uniform_words() != uniforms.len()
            || uniforms.iter().any(|f| !f.is_finite())
            || wls != 0
            || (kernel.tls_per_thread() == 0) != (tls_bytes == 0)
            || !(PREFETCH_PADDING + 16..=8 << 20).contains(&code.len())
            || !code.len().is_multiple_of(16)
            || code[code.len() - PREFETCH_PADDING..]
                .iter()
                .any(|&b| b != 0)
        {
            return Err(invalid("invalid geometry compute kernel or uniforms"));
        }
        let sharing = kernel.groups_per_record();
        let input_bytes = kernel.input_bytes(groups).map_err(io::Error::other)?;
        if !sharing.is_power_of_two()
            || !groups.is_multiple_of(sharing)
            || (groups / sharing).checked_mul(kernel.input_stride()) != Some(input_bytes)
        {
            return Err(invalid("invalid workgroup to input record mapping"));
        }
        let output_bytes = groups
            .checked_mul(kernel.local())
            .and_then(|n| n.checked_mul(kernel.output_stride()))
            .ok_or_else(|| invalid("polygon output span overflow"))?;
        if input_bytes == 0
            || output_bytes == 0
            || kernel.gathers_words() && input_bytes / 4 > 1 << 24
            || offsets[0].checked_add(input_bytes).is_none()
            || offsets[1].checked_add(output_bytes).is_none()
        {
            return Err(invalid("invalid geometry compute range"));
        }
        Ok(Self {
            offsets,
            kernel,
            groups,
            uniforms,
            present,
            threads,
            input_bytes,
            output_bytes,
            tls_bytes,
        })
    }

    fn launch(&self, s: Storage) -> io::Result<Launch<'a>> {
        let address = |mapping: Mapping, offset: u32, len: u32| {
            if u64::from(offset) + u64::from(len) > mapping.size {
                return Err(invalid("geometry compute range exceeds its BO"));
            }
            mapping
                .gpu_va
                .checked_add(offset.into())
                .ok_or_else(|| invalid("geometry compute address overflow"))
        };
        Ok(Launch {
            job: s.job.gpu_va,
            code: s.code.gpu_va,
            input: address(s.raw, self.offsets[0], self.input_bytes)?,
            output: address(s.output, self.offsets[1], self.output_bytes)?,
            tls: s.tls.map_or(0, |m| m.gpu_va),
            groups: self.groups,
            uniforms: self.uniforms,
            shader_present: self.present,
            threads_per_core: self.threads,
        })
    }

    fn graph(&self, s: Storage, image: &[u8; COMPUTE_BYTES]) -> io::Result<(AddressSpace, Chain)> {
        let launch = self.launch(s)?;
        self.kernel
            .validate_with_counter(launch, s.counter.map_or(0, |m| m.gpu_va), image)
            .map_err(io::Error::other)?;
        let header = JobHeader::decode(image).map_err(io::Error::other)?;
        if !probe::fresh(header)
            || header.kind != JobType::Compute
            || header.next != 0
            || header.index != 1
            || header.dependencies != [0, 0]
            || !header.barrier
            || s.tls.is_some() != (self.tls_bytes > 0)
            || s.counter.is_some() != self.kernel.uses_counter()
        {
            return Err(invalid("invalid polygon compute job header or TLS"));
        }
        // Decode the invocation shape independently of the encoder. The
        // group and global IDs use physical counts. The input pointer
        // advances only after a complete run sharing a single record.
        let word = |off: usize| u32::from_le_bytes(image[off..off + 4].try_into().unwrap());
        let local = self.kernel.local();
        let x = local.next_power_of_two().ilog2();
        let y = x + self.groups.next_power_of_two().ilog2();
        let pairs = 2 + (self.kernel.push_words() as u32).div_ceil(2);
        let mut next = 336 + 4 * self.uniforms.len();
        if self.kernel.gathers_records() {
            let records = self.groups / self.kernel.groups_per_record();
            if word(next) != ((records - 1) as f32).to_bits() {
                return Err(invalid("invalid gather record bound"));
            }
            next += 4;
        }
        if self.kernel.gathers_words()
            && word(next) != ((self.input_bytes / 4 - 1) as f32).to_bits()
        {
            return Err(invalid("invalid gather word bound"));
        }
        if word(32) != (local - 1) | ((self.groups - 1) << x)
            || word(36) != x | x << 5 | x << 10 | y << 16 | y << 22 | x << 28
            || word(40) != (local.ilog2() + 3) << 26
            || word(64) != 3
            || word(208) != 0
            || word(240) != 0x1280 | (pairs << 15)
            || word(260) != 31
        {
            return Err(invalid("invalid polygon invocation or register allocation"));
        }
        let all = [
            Some(s.job),
            Some(s.code),
            Some(s.raw),
            Some(s.output),
            s.tls,
            s.counter,
        ];
        let mut space = AddressSpace::new(s.job.file);
        for (i, entry) in all.iter().enumerate() {
            if let Some(m) = entry {
                if !m.gpu_va.is_multiple_of(64)
                    || all[..i]
                        .iter()
                        .flatten()
                        .any(|a| a.handle == m.handle || a.reservation == m.reservation)
                {
                    return Err(invalid("overlapping or misaligned polygon compute storage"));
                }
                space.insert(*m).map_err(io::Error::other)?;
            }
        }
        let length = self.kernel.code().len() as u64;
        s.code.executable(0, length).map_err(io::Error::other)?;
        let job = |offset, len| Address::new(s.job.bo(), offset, len);
        let root = job(0, 192);
        let rsd = job(192, 64);
        let scratch = job(256, 32);
        let uniforms = job(320, 256);
        let mut chain = Chain::new(root);
        let ptr = |i: usize| u64::from_le_bytes(image[i..i + 8].try_into().unwrap());
        chain.reference(root, rsd, ptr(120));
        chain.reference(root, scratch, ptr(176));
        chain.reference(root, uniforms, ptr(112));
        chain.reference(rsd, Address::new(s.code.bo(), 0, length), ptr(192));
        chain.reference(
            uniforms,
            Address::new(
                s.output.bo(),
                self.offsets[1].into(),
                self.output_bytes.into(),
            ),
            ptr(320),
        );
        chain.reference(
            uniforms,
            Address::new(s.raw.bo(), self.offsets[0].into(), self.input_bytes.into()),
            ptr(328),
        );
        if let Some(tls) = s.tls {
            chain.reference(
                scratch,
                Address::new(tls.bo(), 0, self.tls_bytes.into()),
                ptr(264),
            );
        }
        if let Some(counter) = s.counter {
            let offset = self
                .kernel
                .counter_offset()
                .ok_or_else(|| invalid("missing geometry counter VA"))?;
            let after_bounds = next + 4 * usize::from(self.kernel.gathers_words());
            if offset != after_bounds.next_multiple_of(8)
                || offset + 8 > COMPUTE_BYTES
                || image[after_bounds..offset].iter().any(|&b| b != 0)
            {
                return Err(invalid("unaligned geometry counter uniform"));
            }
            chain.reference(uniforms, Address::new(counter.bo(), 0, 4), ptr(offset));
        }
        space.check(&chain).map_err(io::Error::other)?;
        Ok((space, chain))
    }

    pub(in crate::triangle) fn prepare(
        &self,
        d: &Device,
        raw: &Buffer,
        output: &Buffer,
        counter: Option<&Buffer>,
    ) -> io::Result<Command> {
        if [raw, output]
            .iter()
            .any(|b| b.file_id() != d.id() || !b.transfer_data() || b.is_imported())
            || raw.shares_image(output)
            || counter.is_some() != self.kernel.uses_counter()
            || counter.is_some_and(|b| {
                b.file_id() != d.id()
                    || !b.transfer_data()
                    || b.is_imported()
                    || b.shares_image(raw)
                    || b.shares_image(output)
            })
        {
            return Err(invalid("expected private independent geometry buffers"));
        }
        let job = d.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let code = d.allocate(self.kernel.code().len() as u32, MemoryKind::Code)?;
        let tls = (self.tls_bytes != 0)
            .then(|| d.allocate(self.tls_bytes, MemoryKind::Data))
            .transpose()?;
        let s = Storage {
            job: job.mapping(),
            code: code.mapping(),
            raw: raw.mapping(),
            output: output.mapping(),
            tls: tls.as_ref().map(Buffer::mapping),
            counter: counter.map(Buffer::mapping),
        };
        let image = self
            .kernel
            .encode_with_counter(self.launch(s)?, counter.map_or(0, Buffer::gpu_va))
            .map_err(io::Error::other)?;
        let (space, chain) = self.graph(s, &image)?;
        job.write(0, &image)?;
        code.write(0, self.kernel.code())?;
        Ok(Command {
            raw: raw.clone(),
            output: output.clone(),
            counter: counter.cloned(),
            job,
            code,
            tls,
            space,
            chain,
        })
    }
}

pub(in crate::triangle) struct Command {
    raw: Buffer,
    output: Buffer,
    job: Buffer,
    code: Buffer,
    tls: Option<Buffer>,
    counter: Option<Buffer>,
    space: AddressSpace,
    chain: Chain,
}
impl Command {
    pub(in crate::triangle) fn submit(
        self,
        d: &Device,
        ready: &Fence,
        usage: ImageUse<'_>,
    ) -> io::Result<Fence> {
        self.submit_after(d, &[ready], usage)
    }
    pub(in crate::triangle) fn submit_after(
        self,
        d: &Device,
        deps: &[&Fence],
        usage: ImageUse<'_>,
    ) -> io::Result<Fence> {
        let chain = self.space.check(&self.chain).map_err(io::Error::other)?;
        let all = [
            &self.job,
            &self.code,
            &self.raw,
            &self.output,
            self.tls
                .as_ref()
                .or(self.counter.as_ref())
                .unwrap_or(&self.output),
            self.counter.as_ref().unwrap_or(&self.output),
        ];
        // The producer owns its writer until retirement. This dependent
        // submission retains the BO and every predecessor directly.
        d.submit_inner(
            &chain,
            &all[..4 + usize::from(self.tls.is_some()) + usize::from(self.counter.is_some())],
            deps,
            Stage::VertexTiler,
            usage,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::submit::faults;
    use g31_compiler::polygon::Params;
    use std::sync::Arc;

    fn mapping(handle: u32, size: u32) -> Mapping {
        Mapping {
            file: 1,
            handle,
            reservation: handle.into(),
            generation: handle.into(),
            size: size.into(),
            gpu_va: u64::from(handle) << 28,
            bda: false,
        }
    }

    impl Plan<'_> {
        /// Exercise the same encoder and complete reference graph used by
        /// prepare(), with all graph-visible subranges supplied by a test.
        pub(in crate::triangle) fn checked_image(
            &self,
            input: Mapping,
            output: Mapping,
            counter: Option<Mapping>,
        ) -> io::Result<([u8; COMPUTE_BYTES], Vec<u32>)> {
            let s = Storage {
                job: mapping(1, COMPUTE_BYTES as u32),
                code: mapping(2, self.kernel.code().len().next_power_of_two() as u32),
                tls: (self.tls_bytes != 0).then(|| mapping(3, self.tls_bytes)),
                raw: input,
                output,
                counter,
            };
            let image = self
                .kernel
                .encode_with_counter(self.launch(s)?, counter.map_or(0, |m| m.gpu_va))
                .map_err(io::Error::other)?;
            let (space, graph) = self.graph(s, &image)?;
            let checked = space.check(&graph).map_err(io::Error::other)?;
            Ok((image, checked.handles().to_vec()))
        }
    }

    #[test]
    fn geometry_jobs_bind_one_counter_and_keep_prefix_ranges_separate() {
        use g31_compiler::{
            geometry::{Arena, Pipeline},
            glsl::geometry::compile,
        };
        let shader=compile("#version 320 es\nprecision highp float;precision highp int;
            layout(points,invocations=3) in;layout(line_strip,max_vertices=4) out;
            layout(std430,binding=0) buffer Counts { highp uint observed; };
            out vec4 tint;
            void main(){
              atomicAdd(observed,1u);
              if(gl_InvocationID==0) return;
              for(int i=0;i<3;++i){gl_Position=gl_in[0].gl_Position;tint=vec4(float(i));EmitVertex();}
              EndPrimitive();
            }").unwrap();
        let pipeline = Pipeline::new(&shader, 17).unwrap();
        let stages = pipeline.stages(111, 37).unwrap();
        let mut info = faults::fixture().info().clone();
        info.thread_tls_alloc = 256;
        let buffers = pipeline
            .arenas()
            .enumerate()
            .map(|(i, (name, bytes))| (name, mapping(i as u32 + 3, bytes)))
            .collect::<std::collections::BTreeMap<_, _>>();
        let counter = mapping(10, 4);
        let mut tail = false;
        for (i, stage) in stages.iter().enumerate() {
            let k = stage.kernel;
            let plan = Plan::compute(
                k,
                stage.groups,
                &stage.uniforms,
                &info,
                [stage.input.offset, stage.output.offset],
            )
            .unwrap();
            assert_eq!(k.uses_counter(), i == 0);
            assert_eq!(plan.input_bytes, stage.input.bytes);
            assert_eq!(plan.output_bytes, stage.output.bytes);
            let s = Storage {
                job: mapping(1, 576),
                code: mapping(2, k.code().len().next_power_of_two() as u32),
                raw: buffers[&stage.input.arena],
                output: buffers[&stage.output.arena],
                tls: (plan.tls_bytes > 0).then(|| mapping(9, plan.tls_bytes)),
                counter: (i == 0).then_some(counter),
            };
            let launch = plan.launch(s).unwrap();
            let image = k
                .encode_with_counter(launch, s.counter.map_or(0, |m| m.gpu_va))
                .unwrap();
            let ptr = |off: usize| u64::from_le_bytes(image[off..off + 8].try_into().unwrap());
            assert_eq!(ptr(328), s.raw.gpu_va + u64::from(stage.input.offset));
            assert_eq!(ptr(320), s.output.gpu_va + u64::from(stage.output.offset));
            let (space, graph) = plan.graph(s, &image).unwrap();
            let checked = space.check(&graph).unwrap();
            assert_eq!(checked.handles().contains(&counter.handle), i == 0);
            assert_eq!(
                checked.handles().len(),
                4 + usize::from(i == 0) + usize::from(s.tls.is_some())
            );
            if stage.output.offset != 0 {
                assert_eq!(stage.output.arena, Arena::Segments);
                assert_eq!(stage.output.offset, 51 * pipeline.segment_stride());
                assert_eq!(stage.output.bytes, 51 * 16);
                tail = true;
            }
            if i == 0 {
                let at = k.counter_offset().unwrap();
                assert_eq!(at, 344);
                assert_eq!(ptr(at), counter.gpu_va);
                assert_eq!(stage.groups * k.local(), 51);
                for bad in [
                    None,
                    Some(Mapping { size: 3, ..counter }),
                    Some(Mapping { file: 2, ..counter }),
                    Some(Mapping {
                        reservation: s.output.reservation,
                        ..counter
                    }),
                    Some(s.output),
                ] {
                    assert!(plan.graph(Storage { counter: bad, ..s }, &image).is_err());
                }
                let mut bad = image;
                bad[at] ^= 4;
                assert!(plan.graph(s, &bad).is_err());
            } else {
                assert!(
                    plan.graph(
                        Storage {
                            counter: Some(counter),
                            ..s
                        },
                        &image
                    )
                    .is_err()
                );
            }
        }
        assert!(tail);
    }

    #[test]
    fn tessellation_domains_preserve_one_input_record_per_patch() {
        use g31_compiler::{
            glsl::tessellation::{Domain, Mode, Spacing},
            tessellation::{slots, topology},
        };
        let mut info = faults::fixture().info().clone();
        info.max_threads = 256;
        let patches = 7;
        for (domain, spacing, points, level) in [
            (Domain::Triangles, Spacing::Equal, false, 1),
            (Domain::Triangles, Spacing::Even, true, 10),
            (Domain::Quads, Spacing::Odd, false, 64),
            (Domain::Quads, Spacing::Even, true, 63),
            (Domain::Isolines, Spacing::Equal, false, 11),
            (Domain::Isolines, Spacing::Odd, true, 64),
        ] {
            let mode = Mode {
                domain,
                spacing,
                points,
                clockwise: false,
            };
            let capacity = slots(mode, level).unwrap();
            let k = topology(mode, level).unwrap();
            let groups = patches * k.groups_per_record();
            let plan = Plan::compute(&k, groups, &[], &info, [0, 0]).unwrap();
            assert_eq!(plan.input_bytes, patches * 48);
            assert_eq!(plan.output_bytes, patches * capacity * 64);
            let (image, handles) = plan
                .checked_image(
                    mapping(4, plan.input_bytes),
                    mapping(5, plan.output_bytes),
                    None,
                )
                .unwrap();
            let bits = k.local().next_power_of_two().ilog2();
            let inv = u32::from_le_bytes(image[32..36].try_into().unwrap());
            assert_eq!(inv, (groups - 1) << bits | (k.local() - 1));
            assert!(handles.contains(&4) && handles.contains(&5));
            assert!(
                plan.checked_image(
                    mapping(4, plan.input_bytes - 1),
                    mapping(5, plan.output_bytes),
                    None
                )
                .is_err()
            );
            assert!(
                plan.checked_image(
                    mapping(4, plan.input_bytes),
                    mapping(5, plan.output_bytes - 1),
                    None
                )
                .is_err()
            );
        }
    }

    #[test]
    fn grouped_jobs_keep_input_gathers_logical_and_output_invocations_physical() {
        use g31_bifrost::polygon::Builder;
        let mut info = faults::fixture().info().clone();
        info.thread_tls_alloc = 384;
        for run in [1u32, 2, 4, 16, 128, 32768] {
            let groups = 65535 / run * run;
            let records = groups / run;
            let b = Builder::new_grouped(96, 16, 7, run).unwrap();
            let index = b.uniform(0);
            b.atomic_increment_if(b.local_x());
            b.store4(
                0,
                [
                    b.gather(index, 92),
                    b.gather_word(index),
                    b.load(44),
                    b.global_x(),
                ],
            );
            let k = b.finish().unwrap();
            let plan = Plan::compute(&k, groups, &[37.], &info, [48, 16]).unwrap();
            assert_eq!(plan.input_bytes, records * 96);
            assert_eq!(plan.output_bytes, groups * 7 * 16);
            let counter = mapping(6, 4);
            let s = Storage {
                job: mapping(1, 576),
                code: mapping(2, k.code().len().next_power_of_two() as u32),
                raw: mapping(3, 48 + plan.input_bytes),
                output: mapping(4, 16 + plan.output_bytes),
                tls: (plan.tls_bytes != 0).then(|| mapping(5, plan.tls_bytes)),
                counter: Some(counter),
            };
            let image = k
                .encode_with_counter(plan.launch(s).unwrap(), counter.gpu_va)
                .unwrap();
            let word = |i: usize| u32::from_le_bytes(image[i..i + 4].try_into().unwrap());
            assert_eq!(word(32), 6 | ((groups - 1) << 3));
            assert_eq!(word(340), ((records - 1) as f32).to_bits());
            assert_eq!(word(344), ((records * 24 - 1) as f32).to_bits());
            assert_eq!(word(348), 0);
            assert_eq!(word(352), counter.gpu_va as u32);
            let (space, graph) = plan.graph(s, &image).unwrap();
            assert!(space.check(&graph).unwrap().handles().contains(&6));
            for i in [32, 36, 320, 328, 340, 344, 348, 352] {
                let mut bad = image;
                bad[i] ^= 1;
                assert!(plan.graph(s, &bad).is_err());
            }
            assert!(
                plan.graph(
                    Storage {
                        raw: Mapping {
                            size: s.raw.size - 1,
                            ..s.raw
                        },
                        ..s
                    },
                    &image
                )
                .is_err()
            );
            assert!(
                plan.graph(
                    Storage {
                        output: Mapping {
                            size: s.output.size - 1,
                            ..s.output
                        },
                        ..s
                    },
                    &image
                )
                .is_err()
            );
            if run > 1 {
                assert!(Plan::compute(&k, groups - 1, &[37.], &info, [0; 2]).is_err());
            }
        }
    }

    #[test]
    fn gather_bounds_and_subranges_belong_to_the_region_not_the_backing_bo() {
        use g31_bifrost::polygon::Builder;
        let mut info = faults::fixture().info().clone();
        info.max_threads = 256;
        let b = Builder::new(16, 16, 1).unwrap();
        let index = b.uniform(0);
        b.store4(
            0,
            [
                b.gather(index, 12),
                b.gather_word(index),
                b.uniform(1),
                b.group_x(),
            ],
        );
        let k = b.finish().unwrap();
        assert_eq!((k.uniform_words(), k.push_words()), (2, 4));
        let plan = Plan::compute(&k, 19, &[5., 1.], &info, [48, 80]).unwrap();
        let s = Storage {
            job: mapping(1, COMPUTE_BYTES as u32),
            code: mapping(2, k.code().len().next_power_of_two() as u32),
            raw: mapping(3, 48 + 16 * 19),
            output: mapping(4, 80 + 16 * 19),
            tls: None,
            counter: None,
        };
        let image = k.encode(plan.launch(s).unwrap()).unwrap();
        let word = |at: usize| u32::from_le_bytes(image[at..at + 4].try_into().unwrap());
        assert_eq!(word(240), 0x1280 | (4 << 15));
        assert_eq!(word(320), s.output.gpu_va as u32 + 80);
        assert_eq!(word(328), s.raw.gpu_va as u32 + 48);
        assert_eq!(word(344), 18f32.to_bits());
        assert_eq!(word(348), 75f32.to_bits());
        let (space, graph) = plan.graph(s, &image).unwrap();
        assert_eq!(space.check(&graph).unwrap().handles(), [1, 2, 3, 4]);
        for i in [240, 320, 328, 336, 340, 344, 348] {
            let mut bad = image;
            bad[i] ^= 1;
            assert!(plan.graph(s, &bad).is_err());
        }
        assert!(
            plan.graph(
                Storage {
                    raw: Mapping {
                        size: s.raw.size - 1,
                        ..s.raw
                    },
                    ..s
                },
                &image
            )
            .is_err()
        );
        assert!(
            plan.graph(
                Storage {
                    output: Mapping {
                        size: s.output.size - 1,
                        ..s.output
                    },
                    ..s
                },
                &image
            )
            .is_err()
        );
        for offsets in [[4, 0], [0, 4], [u32::MAX - 15, 0], [0, u32::MAX - 15]] {
            assert!(Plan::compute(&k, 19, &[5., 1.], &info, offsets).is_err());
        }
        let b = Builder::new(2048, 16, 1).unwrap();
        b.store4(0, [b.gather_word(b.local_x()); 4]);
        let k = b.finish().unwrap();
        assert!(Plan::compute(&k, 32768, &[], &info, [0; 2]).is_ok());
        assert!(Plan::compute(&k, 32769, &[], &info, [0; 2]).is_err());
    }

    #[test]
    fn polygon_job_ids_select_the_same_last_bytes_as_the_external_fetch() {
        use crate::triangle::polygon::Fetch;
        let mut info = faults::fixture().info().clone();
        info.thread_tls_alloc = 256;
        let uniforms = Params::default().uniforms().unwrap();
        for planes in 0..=8 {
            for points in [false, true] {
                let layout = Layout {
                    varyings: 1,
                    point_size: true,
                    points,
                    clip_mask: ((1u16 << planes) - 1) as u8,
                    flat_mask: 0,
                };
                let kernel = g31_compiler::polygon::compile(layout).unwrap();
                for groups in [1, 3, 16, 65535] {
                    let plan = Plan::new(&kernel, layout, groups, &uniforms, &info).unwrap();
                    let s = Storage {
                        job: mapping(1, COMPUTE_BYTES as u32),
                        code: mapping(2, kernel.code().len().next_power_of_two() as u32),
                        raw: mapping(3, plan.input_bytes),
                        output: mapping(4, plan.output_bytes),
                        tls: (plan.tls_bytes > 0).then(|| mapping(5, plan.tls_bytes)),
                        counter: None,
                    };
                    let image = kernel.encode(plan.launch(s).unwrap()).unwrap();
                    plan.graph(s, &image).unwrap();
                    // Unpack v7.xml Invocation fields as the hardware sees
                    // them. No unused workgroup slots may change global X.
                    let inv = u32::from_le_bytes(image[32..36].try_into().unwrap());
                    let shifts = u32::from_le_bytes(image[36..40].try_into().unwrap());
                    let x = (shifts >> 10) & 63;
                    let y = (shifts >> 16) & 63;
                    assert_eq!(x, shifts >> 28);
                    let local = (inv & ((1 << x) - 1)) + 1;
                    let count = (inv >> x) + 1;
                    assert_eq!((local, count), (9 + planes, groups));
                    assert!(inv < (1 << y));
                    assert_eq!(image[43] >> 2, if local < 16 { 6 } else { 7 });
                    let lanes = if points { 1 } else { 2 };
                    let global_x = count * local - 1;
                    let fetch = Fetch::new(s.output, layout, count, count - 1, local - 1).unwrap();
                    assert_eq!(fetch.first, global_x * lanes);
                    assert_eq!(fetch.vertices, lanes);
                    assert_eq!(fetch.attributes, 3);
                    let end = (fetch.first + fetch.vertices) * 48;
                    assert_eq!(end, plan.output_bytes);
                    assert_eq!(end, (global_x + 1) * kernel.output_stride());
                    assert_eq!(count * 3 * (48 + 16 * planes.div_ceil(4)), plan.input_bytes);
                }
            }
        }
    }
    #[test]
    fn private_tls_covers_every_core_and_overflow_is_rejected_before_submission() {
        use g31_bifrost::polygon::Builder;
        // Normal clip shaders fit the full register file today. Keep the
        // real spill path exercised with a high-pressure kernel of exactly
        // the same three-input/two-output layout and workgroup size.
        let layout = Layout::default();
        let b = Builder::new(48, 32, 9).unwrap();
        let value = b.add(b.load(0), b.uniform(10));
        let live = (1..=180)
            .map(|n| b.mul(value, b.literal(n as f32)))
            .collect::<Vec<_>>();
        let sum = live.into_iter().reduce(|a, v| b.add(a, v)).unwrap();
        b.store4(0, [sum; 4]);
        b.store4(16, [value; 4]);
        let kernel = b.finish().unwrap();
        let mut info = faults::fixture().info().clone();
        info.shader_present = 0b1001;
        info.max_threads = 256;
        let uniforms = [1.; 11];
        let plan = Plan::new(&kernel, layout, 3, &uniforms, &info).unwrap();
        assert!(kernel.tls_per_thread() >= 4 * 120);
        let stride = kernel.tls_per_thread().next_power_of_two();
        assert_eq!(plan.tls_bytes, stride * 4 * 256);
        let tls = mapping(5, plan.tls_bytes);
        let s = Storage {
            job: mapping(1, COMPUTE_BYTES as u32),
            code: mapping(2, kernel.code().len().next_power_of_two() as u32),
            raw: mapping(3, plan.input_bytes),
            output: mapping(4, plan.output_bytes),
            tls: Some(tls),
            counter: None,
        };
        let image = kernel.encode(plan.launch(s).unwrap()).unwrap();
        assert_eq!(image[256], (stride.ilog2() - 4) as u8);
        assert_eq!(&image[264..272], &tls.gpu_va.to_le_bytes());
        let (space, graph) = plan.graph(s, &image).unwrap();
        assert_eq!(space.check(&graph).unwrap().handles(), [1, 2, 3, 4, 5]);
        for wrong in [
            None,
            Some(Mapping {
                size: tls.size - 1,
                ..tls
            }),
            Some(Mapping {
                reservation: s.output.reservation,
                ..tls
            }),
        ] {
            assert!(plan.graph(Storage { tls: wrong, ..s }, &image).is_err());
        }
        info.thread_tls_alloc = u64::from(u32::MAX);
        assert!(Plan::new(&kernel, layout, 3, &uniforms, &info).is_err());
    }

    #[test]
    fn full_clip_grid_covers_all_records_and_private_tls() {
        let mut info = faults::fixture().info().clone();
        info.max_threads = 384;
        info.shader_present = 0b101;
        for points in [false, true] {
            let layout = Layout {
                varyings: 2,
                point_size: true,
                clip_mask: 255,
                flat_mask: 1,
                points,
            };
            let kernel = super::super::kernel(layout).unwrap();
            assert!(Arc::ptr_eq(&kernel, &super::super::kernel(layout).unwrap()));
            let uniforms = Params {
                edges: 5,
                viewport: [1280, 720],
                factor: 0.25,
                units: -2.,
                ..Default::default()
            }
            .uniforms()
            .unwrap();
            let plan = Plan::new(&kernel, layout, 65535, &uniforms, &info).unwrap();
            assert_eq!(plan.input_bytes, 65535 * 3 * 96);
            assert_eq!(plan.output_bytes, 65535 * 17 * 64 * layout.vertex_count());
            assert_eq!(
                plan.tls_bytes,
                if kernel.tls_per_thread() == 0 {
                    0
                } else {
                    kernel.tls_per_thread().max(16).next_power_of_two() * 3 * 384
                }
            );
            let s = Storage {
                job: mapping(1, COMPUTE_BYTES as u32),
                code: mapping(2, kernel.code().len().next_power_of_two() as u32),
                raw: mapping(3, plan.input_bytes),
                output: mapping(4, plan.output_bytes),
                tls: (plan.tls_bytes > 0).then(|| mapping(5, plan.tls_bytes)),
                counter: None,
            };
            let image = kernel.encode(plan.launch(s).unwrap()).unwrap();
            let word = |at: usize| u32::from_le_bytes(image[at..at + 4].try_into().unwrap());
            assert_eq!(word(32), 16 | (65534 << 5));
            assert_eq!(word(240), 0x1280 | (8 << 15));
            assert_eq!(word(320), s.output.gpu_va as u32);
            assert_eq!(word(328), s.raw.gpu_va as u32);
            for (i, value) in uniforms.iter().enumerate() {
                assert_eq!(word(336 + 4 * i), value.to_bits());
            }
            let (mut space, graph) = plan.graph(s, &image).unwrap();
            assert_eq!(
                space.check(&graph).unwrap().handles(),
                &[1, 2, 3, 4, 5][..4 + usize::from(s.tls.is_some())]
            );
            space.remove(s.raw.bo()).unwrap();
            space
                .insert(Mapping {
                    generation: 99,
                    ..s.raw
                })
                .unwrap();
            assert!(space.check(&graph).is_err());
            for ix in [
                0, 16, 24, 32, 36, 40, 112, 120, 176, 192, 208, 240, 256, 260, 264, 320, 328, 336,
                376, 380,
            ] {
                let mut bad = image;
                bad[ix] ^= 1;
                assert!(plan.graph(s, &bad).is_err(), "offset {ix}");
            }
            for bad in [
                Storage {
                    job: Mapping {
                        size: s.job.size - 1,
                        ..s.job
                    },
                    ..s
                },
                Storage {
                    raw: Mapping {
                        size: s.raw.size - 1,
                        ..s.raw
                    },
                    ..s
                },
                Storage {
                    output: Mapping {
                        size: s.output.size - 1,
                        ..s.output
                    },
                    ..s
                },
                Storage {
                    output: Mapping {
                        reservation: s.raw.reservation,
                        ..s.output
                    },
                    ..s
                },
                Storage {
                    output: Mapping {
                        file: 2,
                        ..s.output
                    },
                    ..s
                },
                Storage {
                    code: Mapping {
                        size: s.code.size / 2,
                        ..s.code
                    },
                    ..s
                },
                Storage {
                    tls: if s.tls.is_some() {
                        None
                    } else {
                        Some(mapping(5, 4096))
                    },
                    ..s
                },
            ] {
                assert!(plan.graph(bad, &image).is_err(), "{bad:?}");
            }
            if let Some(tls) = s.tls {
                assert!(
                    plan.graph(
                        Storage {
                            tls: Some(Mapping {
                                size: tls.size - 1,
                                ..tls
                            }),
                            ..s
                        },
                        &image
                    )
                    .is_err()
                );
            }
            for count in [0, 65536, u32::MAX] {
                assert!(Plan::new(&kernel, layout, count, &uniforms, &info).is_err());
            }
            assert!(
                Plan::new(
                    &kernel,
                    Layout {
                        points: !points,
                        ..layout
                    },
                    1,
                    &uniforms,
                    &info
                )
                .is_err()
            );
            assert!(Plan::new(&kernel, layout, 1, &uniforms[..10], &info).is_err());
            info.thread_tls_alloc = 384;
            info.max_threads = 0;
        }
    }
}
